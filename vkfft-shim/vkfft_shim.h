/*
 * vkfft_shim.h — a plain-C facade over VkFFT.
 *
 * Why this exists: VkFFT is a header-only C++ template library, and cgo cannot
 * consume C++ templates. Rather than reimplementing FFT (the self-written GLSL
 * one is limited to power-of-two sizes with a 512 cap per axis, which real
 * mumax3 grids exceed), VkFFT is compiled once into a static library behind a
 * stable C ABI. Go binds that ABI via cgo.
 *
 * Design notes:
 *  - The shim does NOT create Vulkan objects. It borrows instance /
 *    physicalDevice / device / queue / commandPool / fence from the caller, so
 *    a single Vulkan device can be shared between the FFT plans and the rest
 *    of the (future) Vulkan backend.
 *  - Plans are opaque. One plan == one FFT configuration == one VkFFT plan.
 *  - Every function returns 0 on success and a VkFFT error code otherwise;
 *    vkfft_shim_last_error() gives a human-readable string.
 *
 * VkFFT is MIT licensed (see VkFFT/LICENSE).
 */
#ifndef VKFFT_SHIM_H
#define VKFFT_SHIM_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct VkfftShimPlan VkfftShimPlan;

/* Initialise the runtime shader compiler (glslang). Must be called once,
 * before any plan is created, and shut down at exit.
 * Returns 0 on success. */
int vkfft_shim_init(void);

/* Release the runtime shader compiler. */
void vkfft_shim_shutdown(void);

/* Required working-buffer size, in bytes, for a given configuration.
 *
 * VkFFT does not compute this itself — it uses whatever the caller supplies —
 * so the formula lives here. It mirrors the sizing used by VkFFT's own samples:
 *   C2C: 2 * sizeof(float) * n0 * n1 * n2                (complex, interleaved)
 *   R2C: 2 * sizeof(float) * (n0/2 + 1) * n1 * n2        (half the spectrum)
 *
 * This is a pure function: no Vulkan objects are needed, so it can be called
 * before any device exists. */
int vkfft_shim_size(int dim, const int* sizes, int performR2C,
                    unsigned long long* outBytes);

/* Create an FFT plan.
 *
 *   instance/physicalDevice/device/queue/commandPool/fence
 *       Vulkan handles owned by the caller, passed as void* so this header
 *       stays free of Vulkan types (and so C and C++ TUs can both include it).
 *   dim            1, 2 or 3
 *   sizes          dim entries; each is the transform length along that axis
 *   performR2C     1 = real-to-complex (halves memory; mumax3's demag uses this)
 *                  0 = complex-to-complex
 *   normalize      1 = scale the inverse transform by 1/N
 *   fftNswap       1 = enable the "fft-nswap" workaround: for axis-0 plans
 *                  whose dispatch is 1xN, let VkFFT swap the X/Y workgroup
 *                  mapping (dispatch dimensions and shader indices). Decided
 *                  by the caller's quirks table / MUMAX3_VK_WA, never probed
 *                  here from device IDs.
 *   buffer         an already-allocated VkBuffer of at least `bufferBytes`
 *   bufferBytes    its size; must be >= vkfft_shim_size()'s answer
 *   out            receives the new plan
 *   actualBytes    receives the size VkFFT settled on (may be >= bufferBytes
 *                  if it rounds up for memory coalescing)
 *
 * Returns 0 on success, otherwise a VkFFT error code. */
int  vkfft_shim_create(void* instance, void* physicalDevice, void* device,
                       void* queue, void* commandPool, void* fence,
                       int dim, const int* sizes, int performR2C, int normalize,
                       int fftNswap,
                       void* buffer, unsigned long long bufferBytes,
                       VkfftShimPlan** out, unsigned long long* actualBytes);

/* Run the plan on `buffer`. inverse=0 for forward, 1 for inverse.
 * Blocks until the GPU is idle. Returns 0 on success. */
int vkfft_shim_run(VkfftShimPlan* plan, void* buffer, int inverse);

/* Record the plan's commands into an already-open Vulkan command buffer
 * (`commandBuffer` points to a VkCommandBuffer handle). Does not begin, end,
 * submit or wait; the caller batches it with other work on the same queue. */
int vkfft_shim_record(VkfftShimPlan* plan, void* buffer, int inverse,
                      void* commandBuffer);

/* Destroy a plan. Safe to call with NULL. */
void vkfft_shim_destroy(VkfftShimPlan* plan);

/* Last error message (thread-local in practice: one string per plan). */
const char* vkfft_shim_last_error(VkfftShimPlan* plan);

/* VkFFT version string, e.g. "1.3.10". */
const char* vkfft_shim_version(void);

#ifdef __cplusplus
}
#endif

#endif /* VKFFT_SHIM_H */