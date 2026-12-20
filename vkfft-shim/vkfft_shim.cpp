/*
 * vkfft_shim.cpp — C++ implementation of the VkFFT C facade.
 *
 * Compiled with g++ into a static library; see build.sh.
 */
#define VKFFT_BACKEND 0 // 0 = Vulkan
#include "vkFFT.h"

#include "vkfft_shim.h"

#include <vulkan/vulkan.h>
#include <cstring>
#include <string>

struct VkfftShimPlan {
    VkFFTApplication app;
    // VkFFT reads these by pointer, so the plan must own stable storage.
    VkPhysicalDevice physicalDevice;
    VkDevice device;
    VkQueue queue;
    VkCommandPool commandPool;
    VkFence fence;
    VkBuffer buffer;
    uint64_t bufferSize;
    std::string err;
};

extern "C" int vkfft_shim_init(void) {
    // VkFFT compiles its FFT kernels at runtime through glslang's *C* interface
    // (glslang_c_interface.h, which vkFFT.h pulls in) — not the C++ API.
    // Note glslang reports success with a NON-ZERO return, the opposite of the
    // usual convention, which is easy to misread as failure.
    if (glslang_initialize_process() == 0) return 1;
    return 0;
}

extern "C" void vkfft_shim_shutdown(void) { glslang_finalize_process(); }

extern "C" int vkfft_shim_size(int dim, const int* sizes, int performR2C,
                               unsigned long long* outBytes) {
    if (dim < 1 || dim > 3) return VKFFT_ERROR_FFTdim_GT_MAX_FFT_DIMENSIONS;
    unsigned long long n = 1;
    for (int i = 0; i < dim; i++) {
        if (sizes[i] <= 0) return VKFFT_ERROR_EMPTY_size;
        n *= (unsigned long long)sizes[i];
    }
    // Mirror VkFFT's own sample sizing. R2C stores only the positive-frequency
    // half of the first axis, hence (n0/2 + 1).
    unsigned long long first = performR2C ? ((unsigned long long)sizes[0] / 2 + 1) : n;
    if (performR2C) {
        for (int i = 1; i < dim; i++) first *= (unsigned long long)sizes[i];
    }
    *outBytes = 2ull * sizeof(float) * first;
    return VKFFT_SUCCESS;
}

extern "C" int vkfft_shim_create(void* instance, void* physicalDevice, void* device,
                                 void* queue, void* commandPool, void* fence,
                                 int dim, const int* sizes, int performR2C,
                                 int normalize, void* buffer,
                                 unsigned long long bufferBytes,
                                 VkfftShimPlan** out, unsigned long long* actualBytes) {
    (void)instance; // VkFFT does not need the instance
    if (dim < 1 || dim > 3) return VKFFT_ERROR_FFTdim_GT_MAX_FFT_DIMENSIONS;

    VkfftShimPlan* p = new (std::nothrow) VkfftShimPlan();
    if (!p) return VKFFT_ERROR_MALLOC_FAILED;

    // VkFFT validates the config with memcmp against an all-zero template, so
    // the struct MUST be zero-initialised or initialisation fails.
    std::memset(&p->app, 0, sizeof(p->app));
    VkFFTConfiguration config;
    std::memset(&config, 0, sizeof(config));

    p->physicalDevice = *static_cast<VkPhysicalDevice*>(physicalDevice);
    p->device = *static_cast<VkDevice*>(device);
    p->queue = *static_cast<VkQueue*>(queue);
    p->commandPool = *static_cast<VkCommandPool*>(commandPool);
    p->fence = *static_cast<VkFence*>(fence);
    p->buffer = *static_cast<VkBuffer*>(buffer);
    p->bufferSize = bufferBytes;

    config.FFTdim = dim;
    for (int i = 0; i < dim; i++) config.size[i] = sizes[i];
    config.numberBatches = 1;

    config.physicalDevice = &p->physicalDevice;
    config.device = &p->device;
    config.queue = &p->queue;
    config.commandPool = &p->commandPool;
    config.fence = &p->fence;
    config.buffer = &p->buffer;
    // VkFFT treats bufferSize as IN/OUT and rejects a zero value outright:
    // it uses whatever the caller supplies rather than computing a need.
    config.bufferSize = &p->bufferSize;

    config.performR2C = performR2C ? 1 : 0;
    config.normalize = normalize ? 1 : 0;
    // The compiler is initialised once by vkfft_shim_init().
    config.isCompilerInitialized = 1;

    VkFFTResult res = initializeVkFFT(&p->app, config);
    if (res != VKFFT_SUCCESS) {
        p->err = getVkFFTErrorString(res);
        delete p;
        return (int)res;
    }

    if (actualBytes) *actualBytes = p->bufferSize; // VkFFT may have rounded up
    *out = p;
    return VKFFT_SUCCESS;
}

extern "C" int vkfft_shim_run(VkfftShimPlan* plan, void* buffer, int inverse) {
    if (!plan) return VKFFT_ERROR_PLAN_NOT_INITIALIZED;

    plan->buffer = *static_cast<VkBuffer*>(buffer);

    VkCommandBufferAllocateInfo cba = VkCommandBufferAllocateInfo();
    std::memset(&cba, 0, sizeof(cba));
    cba.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cba.commandPool = plan->commandPool;
    cba.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cba.commandBufferCount = 1;

    VkCommandBuffer cmd;
    VkResult r = vkAllocateCommandBuffers(plan->device, &cba, &cmd);
    if (r != VK_SUCCESS) {
        plan->err = "vkAllocateCommandBuffers failed";
        return (int)r;
    }

    VkCommandBufferBeginInfo bgi = VkCommandBufferBeginInfo();
    std::memset(&bgi, 0, sizeof(bgi));
    bgi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bgi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    r = vkBeginCommandBuffer(cmd, &bgi);
    if (r != VK_SUCCESS) {
        plan->err = "vkBeginCommandBuffer failed";
        vkFreeCommandBuffers(plan->device, plan->commandPool, 1, &cmd);
        return (int)r;
    }

    VkFFTLaunchParams lp = VkFFTLaunchParams();
    std::memset(&lp, 0, sizeof(lp));
    lp.commandBuffer = &cmd;
    lp.buffer = &plan->buffer;

    VkFFTResult res = VkFFTAppend(&plan->app, inverse ? 1 : 0, &lp);
    if (res != VKFFT_SUCCESS) {
        plan->err = getVkFFTErrorString(res);
        vkEndCommandBuffer(cmd);
        vkFreeCommandBuffers(plan->device, plan->commandPool, 1, &cmd);
        return (int)res;
    }

    vkEndCommandBuffer(cmd);

    VkSubmitInfo si = VkSubmitInfo();
    std::memset(&si, 0, sizeof(si));
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    r = vkQueueSubmit(plan->queue, 1, &si, plan->fence);
    if (r != VK_SUCCESS) {
        plan->err = "vkQueueSubmit failed";
        vkFreeCommandBuffers(plan->device, plan->commandPool, 1, &cmd);
        return (int)r;
    }
    vkWaitForFences(plan->device, 1, &plan->fence, VK_TRUE, ~0ull);
    vkResetFences(plan->device, 1, &plan->fence);
    vkFreeCommandBuffers(plan->device, plan->commandPool, 1, &cmd);
    return VKFFT_SUCCESS;
}

extern "C" void vkfft_shim_destroy(VkfftShimPlan* plan) { delete plan; }

extern "C" const char* vkfft_shim_last_error(VkfftShimPlan* plan) {
    static const char* none = "";
    if (!plan) return none;
    return plan->err.c_str();
}

extern "C" const char* vkfft_shim_version(void) {
    static std::string v;
    if (v.empty()) {
        uint32_t ver = VkFFTGetVersion();
        v = std::to_string((ver >> 16) & 0xFFFF) + "." +
            std::to_string((ver >> 8) & 0xFF) + "." + std::to_string(ver & 0xFF);
    }
    return v.c_str();
}