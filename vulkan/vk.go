// Package vulkan is a Vulkan backend of mumax3's cu (CUDA driver)
// interface, so the simulator can run on AMD/Intel/Apple GPUs.
//
// This cut covers the memory layer. On unified-memory devices (APUs such as
// AMD Strix Halo) buffers are allocated DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT
// and transferred by direct mapping; on discrete GPUs a staging path will be
// added later. Kernel dispatch comes after this.
package vulkan

/*
// The Vulkan loader header/include path is environment-driven (CGO_CFLAGS,
// set by build.proj on Windows and vkfft-shim/build.sh on Linux); the
// platform-specific library names live in cgo_windows.go / cgo_unix.go.
// Nothing machine-specific is hardcoded here.
#include <vulkan/vulkan.h>
#include <string.h>
#include <stdlib.h>
*/
import "C"
import (
	"fmt"
	"os"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"unsafe"

	"github.com/mumax/3/timer"
)

// MUMAX3_VK_SYNC_TRACE=n: print n stack traces at Device.Sync (diagnostic).
var (
	syncTraceMu   sync.Mutex
	syncTraceLeft = -1 // <0: disabled; set from env on first Sync
)

// Device is a Vulkan logical device + compute queue.
type Device struct {
	inst     C.VkInstance
	phys     C.VkPhysicalDevice
	dev      C.VkDevice
	queue    C.VkQueue
	qfam     C.uint
	pool     C.VkCommandPool
	memProps C.VkPhysicalDeviceMemoryProperties
	name     string

	apiVersion uint32 // VK_MAKE_VERSION of the driver's Vulkan API level
	deviceType uint32 // C.VkPhysicalDeviceType: discrete/integrated/virtual/CPU
	vendorID   uint32 // VkPhysicalDeviceProperties::vendorID
	deviceID   uint32 // VkPhysicalDeviceProperties::deviceID

	maxAllocSize uint64 // VkPhysicalDeviceLimits::maxMemoryAllocationSize

	// hasAtomicFloat reports whether VK_EXT_shader_atomic_float was enabled,
	// which reducesum/reducedot need for float atomicAdd.
	hasAtomicFloat bool

	// --- batched-dispatch ring (see dispatch.go) ---
	// Commands are appended to one open command buffer and submitted once
	// per Sync() (or when a batch fills up). The ring of command buffers +
	// fences lets the host record the next batch while a previous one is in
	// flight; a slot is only reused after its fence has signalled.
	ringN     int
	ringIdx   int
	ringCmds  []C.VkCommandBuffer
	ringFence []C.VkFence
	ringPend  []bool
	ringMu    sync.Mutex
	batchOpen bool
	batchSlot int
	batchOps  int
	batchWork uint64

	// C-memory slots shared by every submission (cgo pointer rule: structs
	// that carry pointer members live in C memory). cmdHandles[i] holds the
	// ring command buffer of slot i; submitInfo[i] is a pre-built
	// VkSubmitInfo referencing it; waitSlot is a scratch fence handle for
	// vkWaitForFences/vkResetFences; fftBufSlot is a scratch VkBuffer handle
	// passed to the VkFFT shim during batched recording.
	cmdHandles unsafe.Pointer
	submitInfo unsafe.Pointer
	waitSlot   unsafe.Pointer
	fftBufSlot unsafe.Pointer

	// bindEpoch is bumped whenever a VkBuffer is actually destroyed, so
	// programs invalidate cached descriptor sets that reference it.
	bindEpoch uint64
}

// ringSize is the number of in-flight dispatch slots. A burst longer than
// this throttles by waiting on the oldest fence — natural backpressure.
const ringSize = 64

// HasAtomicFloat reports whether float atomicAdd on storage buffers is
// available on this device.
func (d *Device) HasAtomicFloat() bool { return d.hasAtomicFloat }

// deviceIndex is the explicitly selected Vulkan GPU index (-1 = auto:
// discrete > integrated, skip CPU/virtual). Set by SetDeviceIndex from the
// -gpu flag; MUMAX3_VK_DEVICE can also override it (index or name substring).
var deviceIndex = -1

// SetDeviceIndex selects a GPU by index among usable compute devices
// (same order/count as DeviceCount). Pass -1 to restore automatic selection.
func SetDeviceIndex(i int) { deviceIndex = i }

// New initializes Vulkan and selects a GPU (discrete > integrated, skips CPU).
func New() (*Device, error) {
	d := &Device{}

	var ci C.VkInstanceCreateInfo
	ci.sType = C.VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO
	if r := C.vkCreateInstance(&ci, nil, &d.inst); r != C.VK_SUCCESS {
		return nil, fmt.Errorf("vkCreateInstance: %d", int32(r))
	}

	var n C.uint32_t
	C.vkEnumeratePhysicalDevices(d.inst, &n, nil)
	if n == 0 {
		return nil, fmt.Errorf("no Vulkan physical devices")
	}
	phys := make([]C.VkPhysicalDevice, n)
	C.vkEnumeratePhysicalDevices(d.inst, &n, &phys[0])

	sel, err := selectGPU(phys, deviceIndex)
	if err != nil {
		return nil, err
	}
	d.phys = sel
	if d.phys == nil {
		return nil, fmt.Errorf("no GPU physical device (only CPU rasterizer?)")
	}
	var props C.VkPhysicalDeviceProperties
	C.vkGetPhysicalDeviceProperties(d.phys, &props)
	d.name = C.GoString(&props.deviceName[0])
	d.apiVersion = uint32(props.apiVersion)
	d.deviceType = uint32(props.deviceType)
	d.vendorID = uint32(props.vendorID)
	d.deviceID = uint32(props.deviceID)

	// maxMemoryAllocationSize lives in VkPhysicalDeviceMaintenance3Properties
	// (reached through the pNext chain of vkGetPhysicalDeviceProperties2), not
	// in VkPhysicalDeviceLimits. It caps one vkAllocateMemory — the arena is a
	// single allocation, so this is the effective memory-pool ceiling.
	// Both structs live in C memory: a Go pointer anywhere in the pNext chain
	// would trip cgo's pointer-passing checks.
	m3 := (*C.VkPhysicalDeviceMaintenance3Properties)(
		C.calloc(1, C.size_t(unsafe.Sizeof(C.VkPhysicalDeviceMaintenance3Properties{}))))
	defer C.free(unsafe.Pointer(m3))
	props2 := (*C.VkPhysicalDeviceProperties2)(
		C.calloc(1, C.size_t(unsafe.Sizeof(C.VkPhysicalDeviceProperties2{}))))
	defer C.free(unsafe.Pointer(props2))
	m3.sType = C.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES
	props2.sType = C.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2
	props2.pNext = unsafe.Pointer(m3)
	C.vkGetPhysicalDeviceProperties2(d.phys, props2)
	d.maxAllocSize = uint64(m3.maxMemoryAllocationSize)

	// queue family supporting COMPUTE
	var nq C.uint32_t
	C.vkGetPhysicalDeviceQueueFamilyProperties(d.phys, &nq, nil)
	qs := make([]C.VkQueueFamilyProperties, nq)
	C.vkGetPhysicalDeviceQueueFamilyProperties(d.phys, &nq, &qs[0])
	d.qfam = ^C.uint(0)
	for i := range qs {
		if qs[i].queueFlags&C.VK_QUEUE_COMPUTE_BIT != 0 {
			d.qfam = C.uint(i)
			break
		}
	}
	if d.qfam == ^C.uint(0) {
		return nil, fmt.Errorf("no compute queue family on %s", d.name)
	}

	// --- optional device extensions ---
	// Vulkan features are opt-in: a shader doing float atomicAdd will not run
	// unless VK_EXT_shader_atomic_float is both supported by the GPU and
	// enabled here, with the matching feature struct set to VK_TRUE.
	supported := d.supportedExtensions()

	var afFeat *C.VkPhysicalDeviceShaderAtomicFloatFeaturesEXT
	var extNames []*C.char
	if supported["VK_EXT_shader_atomic_float"] {
		// Ask the driver what it actually supports FIRST, then enable exactly
		// that. Requesting an unsupported feature makes vkCreateDevice fail —
		// and confusingly it reports VK_ERROR_EXTENSION_NOT_PRESENT (-8)
		// rather than FEATURE_NOT_PRESENT, which sends you hunting for a typo
		// in the extension name.
		query := (*C.VkPhysicalDeviceShaderAtomicFloatFeaturesEXT)(
			C.calloc(1, C.size_t(unsafe.Sizeof(C.VkPhysicalDeviceShaderAtomicFloatFeaturesEXT{}))))
		defer C.free(unsafe.Pointer(query))
		query.sType = C.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT
		f2 := (*C.VkPhysicalDeviceFeatures2)(zalloc(sizeof[C.VkPhysicalDeviceFeatures2]()))
		defer C.free(unsafe.Pointer(f2))
		f2.sType = C.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2
		f2.pNext = unsafe.Pointer(query)
		C.vkGetPhysicalDeviceFeatures2(d.phys, f2)

		afFeat = (*C.VkPhysicalDeviceShaderAtomicFloatFeaturesEXT)(
			C.calloc(1, C.size_t(unsafe.Sizeof(C.VkPhysicalDeviceShaderAtomicFloatFeaturesEXT{}))))
		defer C.free(unsafe.Pointer(afFeat))
		afFeat.sType = C.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT
		*afFeat = *query
		extNames = append(extNames, C.CString("VK_EXT_shader_atomic_float"))
	}
	defer func() {
		for _, e := range extNames {
			C.free(unsafe.Pointer(e))
		}
	}()

	// logical device + queue.
	// These structs hold pointers, so they must live in C memory: cgo rejects a
	// Go pointer whose target memory itself contains Go pointers.
	cPrio := C.calloc(1, C.size_t(unsafe.Sizeof(C.float(0))))
	cQInfo := (*C.VkDeviceQueueCreateInfo)(C.calloc(1, C.size_t(unsafe.Sizeof(C.VkDeviceQueueCreateInfo{}))))
	cDCI := (*C.VkDeviceCreateInfo)(C.calloc(1, C.size_t(unsafe.Sizeof(C.VkDeviceCreateInfo{}))))
	defer func() {
		C.free(cPrio)
		C.free(unsafe.Pointer(cQInfo))
		C.free(unsafe.Pointer(cDCI))
	}()
	*(*C.float)(cPrio) = 1.0

	cQInfo.sType = C.VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO
	cQInfo.queueFamilyIndex = d.qfam
	cQInfo.queueCount = 1
	cQInfo.pQueuePriorities = (*C.float)(cPrio)

	cDCI.sType = C.VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO
	cDCI.queueCreateInfoCount = 1
	cDCI.pQueueCreateInfos = cQInfo
	if afFeat != nil {
		cDCI.pNext = unsafe.Pointer(afFeat)
		d.hasAtomicFloat = true
	}
	if len(extNames) > 0 {
		cexts := zalloc(sizeof[*C.char]() * len(extNames))
		defer C.free(cexts)
		dst := unsafe.Slice((**C.char)(cexts), len(extNames))
		for i, e := range extNames {
			dst[i] = e
		}
		cDCI.enabledExtensionCount = C.uint32_t(len(extNames))
		cDCI.ppEnabledExtensionNames = (**C.char)(cexts)
	}
	if r := C.vkCreateDevice(d.phys, cDCI, nil, &d.dev); r != C.VK_SUCCESS {
		return nil, fmt.Errorf("vkCreateDevice: %d", int32(r))
	}
	C.vkGetDeviceQueue(d.dev, d.qfam, 0, &d.queue)

	// command pool (used later for dispatches)
	var pi C.VkCommandPoolCreateInfo
	pi.sType = C.VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO
	pi.flags = C.VK_COMMAND_POOL_CREATE_TRANSIENT_BIT
	pi.queueFamilyIndex = d.qfam
	if r := C.vkCreateCommandPool(d.dev, &pi, nil, &d.pool); r != C.VK_SUCCESS {
		return nil, fmt.Errorf("vkCreateCommandPool: %d", int32(r))
	}

	C.vkGetPhysicalDeviceMemoryProperties(d.phys, &d.memProps)

	if err := d.initRing(ringSize); err != nil {
		return nil, err
	}
	return d, nil
}

// initRing preallocates the dispatch ring: `n` command buffers, `n` binary
// fences, and the C-memory submission slots. See Device.ringN.
func (d *Device) initRing(n int) error {
	d.ringN = n
	d.ringCmds = make([]C.VkCommandBuffer, n)
	d.ringFence = make([]C.VkFence, n)
	d.ringPend = make([]bool, n)

	// Command buffers: allocate all at once. The output handle array lives in
	// C memory (it is a pointer argument), then gets copied into the Go ring.
	tmp := C.malloc(C.size_t(n) * C.size_t(sizeof[C.VkCommandBuffer]()))
	var cba C.VkCommandBufferAllocateInfo
	cba.sType = C.VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO
	cba.commandPool = d.pool
	cba.level = C.VK_COMMAND_BUFFER_LEVEL_PRIMARY
	cba.commandBufferCount = C.uint32_t(n)
	r := C.vkAllocateCommandBuffers(d.dev, &cba, (*C.VkCommandBuffer)(tmp))
	copy(d.ringCmds[:], unsafe.Slice((*C.VkCommandBuffer)(tmp), n))
	C.free(tmp)
	if r != C.VK_SUCCESS {
		return fmt.Errorf("vkAllocateCommandBuffers(ring): %d", int32(r))
	}

	var fci C.VkFenceCreateInfo
	fci.sType = C.VK_STRUCTURE_TYPE_FENCE_CREATE_INFO
	for i := range d.ringFence {
		if r := C.vkCreateFence(d.dev, &fci, nil, &d.ringFence[i]); r != C.VK_SUCCESS {
			return fmt.Errorf("vkCreateFence(ring): %d", int32(r))
		}
	}

	// Per-slot command-buffer handles + submit infos, in C memory.
	d.cmdHandles = C.calloc(1, C.size_t(n)*C.size_t(sizeof[C.VkCommandBuffer]()))
	ch := unsafe.Slice((*C.VkCommandBuffer)(d.cmdHandles), n)
	for i := range ch {
		ch[i] = d.ringCmds[i]
	}
	d.submitInfo = C.calloc(1, C.size_t(n)*C.size_t(sizeof[C.VkSubmitInfo]()))
	si := unsafe.Slice((*C.VkSubmitInfo)(d.submitInfo), n)
	for i := range si {
		si[i].sType = C.VK_STRUCTURE_TYPE_SUBMIT_INFO
		si[i].commandBufferCount = 1
		si[i].pCommandBuffers = (*C.VkCommandBuffer)(
			unsafe.Add(d.cmdHandles, uintptr(i)*uintptr(sizeof[C.VkCommandBuffer]())))
	}
	d.waitSlot = C.calloc(1, C.size_t(sizeof[C.VkFence]()))
	d.fftBufSlot = C.calloc(1, C.size_t(sizeof[C.VkBuffer]()))
	d.batchOpen = false
	d.batchSlot = 0
	d.batchOps = 0
	d.batchWork = 0
	return nil
}

// Name returns the selected GPU's name.
func (d *Device) Name() string { return d.name }

// APIVersion returns the device's Vulkan API level as "major.minor.patch"
// (e.g. "1.4.303"), as reported by the driver.
func (d *Device) APIVersion() string {
	return fmt.Sprintf("%d.%d.%d",
		(d.apiVersion>>22)&0x7F, (d.apiVersion>>12)&0x3FF, d.apiVersion&0xFFF)
}

// MaxMemoryAllocationSize returns VkPhysicalDeviceLimits::maxMemoryAllocationSize:
// the largest size a single vkAllocateMemory may request. The arena is one
// allocation, so this is the effective ceiling on the memory pool; asking for
// more is refused outright by the driver (e.g. Intel iGPU reports 0xffff0000).
func (d *Device) MaxMemoryAllocationSize() uint64 { return d.maxAllocSize }

// DeviceType names the class of the physical device: a discrete GPU, an
// integrated GPU (APU/iGPU), a virtual GPU, or a CPU fallback.
func (d *Device) DeviceType() string {
	switch d.deviceType {
	case uint32(C.VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU):
		return "discrete GPU"
	case uint32(C.VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU):
		return "integrated GPU (APU/iGPU)"
	case uint32(C.VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU):
		return "virtual GPU"
	case uint32(C.VK_PHYSICAL_DEVICE_TYPE_CPU):
		return "CPU (software rasterizer)"
	default:
		return "other GPU"
	}
}

// TotalMem returns the total size of the device-local memory heaps, in bytes.
// On unified-memory devices this counts the shared RAM attributed to the GPU.
func (d *Device) TotalMem() uint64 {
	var total uint64
	for i := C.uint32_t(0); i < d.memProps.memoryHeapCount; i++ {
		if C.VkMemoryHeapFlags(d.memProps.memoryHeaps[i].flags)&C.VK_MEMORY_HEAP_DEVICE_LOCAL_BIT != 0 {
			total += uint64(d.memProps.memoryHeaps[i].size)
		}
	}
	return total
}

// supportedExtensions returns the set of device extension names the selected
// GPU reports as available.
func (d *Device) supportedExtensions() map[string]bool {
	var n C.uint32_t
	C.vkEnumerateDeviceExtensionProperties(d.phys, nil, &n, nil)
	if n == 0 {
		return nil
	}
	props := make([]C.VkExtensionProperties, n)
	C.vkEnumerateDeviceExtensionProperties(d.phys, nil, &n, &props[0])
	out := make(map[string]bool, n)
	for i := range props {
		out[C.GoString(&props[i].extensionName[0])] = true
	}
	return out
}

// usableGPU reports whether a physical device is a real GPU (not CPU or
// virtual) with a compute-capable queue family. This mirrors DeviceCount.
func usableGPU(p C.VkPhysicalDevice) bool {
	var pr C.VkPhysicalDeviceProperties
	C.vkGetPhysicalDeviceProperties(p, &pr)
	if pr.deviceType == C.VK_PHYSICAL_DEVICE_TYPE_CPU ||
		pr.deviceType == C.VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU {
		return false
	}
	var nq C.uint32_t
	C.vkGetPhysicalDeviceQueueFamilyProperties(p, &nq, nil)
	if nq == 0 {
		return false
	}
	qs := make([]C.VkQueueFamilyProperties, nq)
	C.vkGetPhysicalDeviceQueueFamilyProperties(p, &nq, &qs[0])
	for j := range qs {
		if qs[j].queueFlags&C.VK_QUEUE_COMPUTE_BIT != 0 {
			return true
		}
	}
	return false
}

func gpuName(p C.VkPhysicalDevice) string {
	var pr C.VkPhysicalDeviceProperties
	C.vkGetPhysicalDeviceProperties(p, &pr)
	return C.GoString(&pr.deviceName[0])
}

func gpuList(phys []C.VkPhysicalDevice) []C.VkPhysicalDevice {
	var out []C.VkPhysicalDevice
	for _, p := range phys {
		if usableGPU(p) {
			out = append(out, p)
		}
	}
	return out
}

func gpuNames(gpus []C.VkPhysicalDevice) string {
	parts := make([]string, len(gpus))
	for i, p := range gpus {
		parts[i] = fmt.Sprintf("[%d] %s", i, gpuName(p))
	}
	return strings.Join(parts, ", ")
}

// selectGPU applies (in order): MUMAX3_VK_DEVICE, an explicit index, then the
// automatic discrete-preferred choice. MUMAX3_VK_DEVICE may be a 0-based index
// in the usable-GPU list or a case-insensitive device-name substring.
func selectGPU(phys []C.VkPhysicalDevice, idx int) (C.VkPhysicalDevice, error) {
	gpus := gpuList(phys)
	if len(gpus) == 0 {
		return nil, fmt.Errorf("no GPU physical device (only CPU rasterizer?)")
	}
	if v := strings.TrimSpace(os.Getenv("MUMAX3_VK_DEVICE")); v != "" {
		if n, err := strconv.Atoi(v); err == nil {
			idx = n
		} else {
			for _, p := range gpus {
				if strings.Contains(strings.ToLower(gpuName(p)), strings.ToLower(v)) {
					return p, nil
				}
			}
			return nil, fmt.Errorf("MUMAX3_VK_DEVICE=%q matches no usable Vulkan GPU (%s)", v, gpuNames(gpus))
		}
	}
	if idx >= 0 {
		if idx >= len(gpus) {
			return nil, fmt.Errorf("GPU index %d out of range; found %d usable Vulkan GPU(s): %s", idx, len(gpus), gpuNames(gpus))
		}
		return gpus[idx], nil
	}
	// Automatic: prefer discrete, then integrated.
	var integrated C.VkPhysicalDevice
	gotIntegrated := false
	for _, p := range gpus {
		var pr C.VkPhysicalDeviceProperties
		C.vkGetPhysicalDeviceProperties(p, &pr)
		if pr.deviceType == C.VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU {
			return p, nil
		}
		if pr.deviceType == C.VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU && !gotIntegrated {
			integrated = p
			gotIntegrated = true
		}
	}
	if gotIntegrated {
		return integrated, nil
	}
	return gpus[0], nil
}

// findMemType returns a memory type index compatible with reqBits whose
// propertyFlags include all of `want`, preferring types whose backing heap can
// actually hold allocSize bytes. A type whose heap is smaller than the
// allocation can never satisfy it — the driver returns
// VK_ERROR_OUT_OF_DEVICE_MEMORY regardless of how much free space it reports —
// so such types are skipped. This rescues discrete GPUs whose only
// host-visible device-local type sits on a tiny ReBAR BAR (e.g. a 214 MiB
// window on an RTX 2060): a large buffer that cannot fit the BAR falls back to
// the full device-local heap instead of failing.
func (d *Device) findMemType(reqBits uint32, want C.VkMemoryPropertyFlags, allocSize uint64) C.uint {
	// Pass 1: exact property match, compatible, heap big enough.
	for i := range d.memProps.memoryTypes {
		f := d.memProps.memoryTypes[i].propertyFlags
		if f&want == want && reqBits&(1<<uint(i)) != 0 && d.heapFits(i, allocSize) {
			return C.uint(i)
		}
	}
	// Pass 2: relax to plain DEVICE_LOCAL. GPU-resident buffers (FFT working
	// buffers, shader storage) never need to be host-mappable, so when the only
	// host-visible device-local type is on a too-small BAR heap, drop that
	// requirement and use the full device-local heap.
	deviceLocal := C.VkMemoryPropertyFlags(C.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
	for i := range d.memProps.memoryTypes {
		f := d.memProps.memoryTypes[i].propertyFlags
		if f&deviceLocal == deviceLocal && reqBits&(1<<uint(i)) != 0 && d.heapFits(i, allocSize) {
			return C.uint(i)
		}
	}
	// Pass 3: any compatible type with a sufficient heap.
	for i := range d.memProps.memoryTypes {
		if reqBits&(1<<uint(i)) != 0 && d.heapFits(i, allocSize) {
			return C.uint(i)
		}
	}
	// Pass 4: last resort — first compatible type; the driver reports a clear
	// error if the allocation truly cannot proceed.
	for i := range d.memProps.memoryTypes {
		if reqBits&(1<<uint(i)) != 0 {
			return C.uint(i)
		}
	}
	return 0
}

// heapFits reports whether the heap backing memory type typeIdx has at least
// allocSize bytes of total capacity. Heaps smaller than the allocation can
// never hold it, so they are excluded from type selection.
func (d *Device) heapFits(typeIdx int, allocSize uint64) bool {
	if typeIdx < 0 || typeIdx >= int(d.memProps.memoryTypeCount) {
		return false
	}
	heapIdx := int(d.memProps.memoryTypes[typeIdx].heapIndex)
	if heapIdx < 0 || heapIdx >= int(d.memProps.memoryHeapCount) {
		return false
	}
	return uint64(d.memProps.memoryHeaps[heapIdx].size) >= allocSize
}

// Buffer is a GPU-resident allocation.
type Buffer struct {
	handle C.VkBuffer
	mem    C.VkDeviceMemory
	// offset is where this buffer's data starts inside mem. It is zero for
	// standalone allocations, but an Arena binds each block at some offset into
	// one shared region, so copies must account for it.
	offset uint64
	// descOff is where the visible data starts inside the VkBuffer itself.
	// It is zero for whole-block views; a sub-block view (MemPool.Bindable,
	// used when a token points inside a block) sets it to the relative offset
	// so shader bindings address the right data.
	descOff uint64
	size    uint64
	dev     *Device

	// arenaOwned marks a Buffer that is a view into an Arena rather than an
	// independent allocation, so Free() must not destroy the underlying memory.
	arenaOwned bool
}

// Alloc creates a buffer of `size` bytes.
func (d *Device) Alloc(size uint64) (*Buffer, error) {
	var ci C.VkBufferCreateInfo
	ci.sType = C.VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO
	ci.size = C.VkDeviceSize(size)
	ci.usage = C.VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
		C.VK_BUFFER_USAGE_TRANSFER_DST_BIT |
		C.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
		C.VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT
	ci.sharingMode = C.VK_SHARING_MODE_EXCLUSIVE

	var buf C.VkBuffer
	if r := C.vkCreateBuffer(d.dev, &ci, nil, &buf); r != C.VK_SUCCESS {
		return nil, fmt.Errorf("vkCreateBuffer: %d", int32(r))
	}

	var req C.VkMemoryRequirements
	C.vkGetBufferMemoryRequirements(d.dev, buf, &req)

	// prefer unified memory (GPU-fast + host-mappable + coherent)
	want := C.VkMemoryPropertyFlags(C.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
		C.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
		C.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
	idx := d.findMemType(uint32(req.memoryTypeBits), want, uint64(req.size))
	if MemLogEnabled() {
		mt := int(idx)
		heapIdx := int(d.memProps.memoryTypes[mt].heapIndex)
		LogMem("Device.Alloc %s -> memType=%d heap=%d (heap %s)", humanBytes(size), mt, heapIdx, humanBytes(uint64(d.memProps.memoryHeaps[heapIdx].size)))
	}

	var mi C.VkMemoryAllocateInfo
	mi.sType = C.VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO
	mi.allocationSize = req.size
	mi.memoryTypeIndex = C.uint32_t(idx)

	var mem C.VkDeviceMemory
	if r := C.vkAllocateMemory(d.dev, &mi, nil, &mem); r != C.VK_SUCCESS {
		C.vkDestroyBuffer(d.dev, buf, nil)
		return nil, fmt.Errorf("vkAllocateMemory(size=%d,type=%d): %d", size, idx, int32(r))
	}
	if r := C.vkBindBufferMemory(d.dev, buf, mem, 0); r != C.VK_SUCCESS {
		C.vkFreeMemory(d.dev, mem, nil)
		C.vkDestroyBuffer(d.dev, buf, nil)
		return nil, fmt.Errorf("vkBindBufferMemory: %d", int32(r))
	}
	return &Buffer{handle: buf, mem: mem, size: size, dev: d}, nil
}

// Free releases the buffer and its memory.
func (b *Buffer) Free() {
	if b == nil || b.dev == nil {
		return
	}
	// Make sure no recorded/submitted batch still references this buffer.
	b.dev.Sync()
	C.vkDestroyBuffer(b.dev.dev, b.handle, nil)
	if !b.arenaOwned {
		C.vkFreeMemory(b.dev.dev, b.mem, nil)
	}
	b.dev.invalidateBindCache()
	b.dev = nil
}

// Upload copies host data into the buffer (host -> device).
func (d *Device) Upload(b *Buffer, data []byte) error {
	if len(data) == 0 {
		return nil
	}
	p, err := d.mapMem(b)
	if err != nil {
		return err
	}
	C.memcpy(p, unsafe.Pointer(&data[0]), C.size_t(len(data)))
	C.vkUnmapMemory(d.dev, b.mem)
	return nil
}

// Download copies the buffer back to a fresh host slice (device -> host).
func (d *Device) Download(b *Buffer) ([]byte, error) {
	out := make([]byte, b.size)
	if len(out) == 0 {
		return out, nil
	}
	p, err := d.mapMem(b)
	if err != nil {
		return nil, err
	}
	C.memcpy(unsafe.Pointer(&out[0]), p, C.size_t(len(out)))
	C.vkUnmapMemory(d.dev, b.mem)
	return out, nil
}

func (d *Device) mapMem(b *Buffer) (unsafe.Pointer, error) {
	var p unsafe.Pointer
	// Map the sub-range belonging to this buffer, not the whole allocation:
	// Arena blocks live at non-zero offsets inside a shared region.
	r := C.vkMapMemory(d.dev, b.mem, C.VkDeviceSize(b.offset), C.VkDeviceSize(b.size), 0, &p)
	if r != C.VK_SUCCESS {
		return nil, fmt.Errorf("vkMapMemory(offset=%d,size=%d): %d", b.offset, b.size, int32(r))
	}
	return p, nil
}

// Sync blocks until all queued device work is complete and resets the
// dispatch ring. This is the single place the host waits for the GPU; every
// host<->device transfer and every buffer free goes through it (directly or
// via cuda.Sync), so asynchronous dispatches are always drained before their
// results are observed or their memory is reused.
func (d *Device) Sync() {
	syncTraceMu.Lock()
	if syncTraceLeft < 0 {
		if v := os.Getenv("MUMAX3_VK_SYNC_TRACE"); v != "" {
			if n, err := strconv.Atoi(v); err == nil {
				syncTraceLeft = n
			}
		}
	}
	if syncTraceLeft > 0 {
		syncTraceLeft--
		buf := make([]byte, 4096)
		n := runtime.Stack(buf, false)
		fmt.Fprintf(os.Stderr, "=== Sync trace (%d left) ===\n%s", syncTraceLeft, buf[:n])
	}
	syncTraceMu.Unlock()
	timer.Start("vkSync")
	d.ringMu.Lock()
	if d.hasPendingWorkLocked() {
		if err := d.flushBatchLocked(false); err != nil {
			fmt.Fprintf(os.Stderr, "vulkan: Sync flush: %v\n", err)
		}
		C.vkQueueWaitIdle(d.queue)
		for i := range d.ringFence {
			*(*C.VkFence)(d.waitSlot) = d.ringFence[i]
			C.vkResetFences(d.dev, 1, (*C.VkFence)(d.waitSlot))
			d.ringPend[i] = false
		}
		d.ringIdx = 0
		d.batchOpen = false
		d.batchSlot = 0
		d.batchOps = 0
		d.batchWork = 0
	}
	d.ringMu.Unlock()
	timer.Stop("vkSync")
}

// hasPendingWorkLocked reports whether any batch is still open or in flight.
func (d *Device) hasPendingWorkLocked() bool {
	if d.batchOpen {
		return true
	}
	for _, p := range d.ringPend {
		if p {
			return true
		}
	}
	return false
}

// syncIfPending drains the device only if there is outstanding work.
func (d *Device) syncIfPending() {
	d.ringMu.Lock()
	pend := d.hasPendingWorkLocked()
	d.ringMu.Unlock()
	if pend {
		d.Sync()
	}
}

// Destroy releases the logical device and instance.
func (d *Device) Destroy() {
	if d.dev != nil {
		if d.queue != nil {
			d.Sync()
		}
		for i := range d.ringFence {
			C.vkDestroyFence(d.dev, d.ringFence[i], nil)
		}
		C.free(d.cmdHandles)
		C.free(d.submitInfo)
		C.free(d.waitSlot)
		C.free(d.fftBufSlot)
		C.vkDestroyCommandPool(d.dev, d.pool, nil)
		C.vkDestroyDevice(d.dev, nil)
	}
	if d.inst != nil {
		C.vkDestroyInstance(d.inst, nil)
	}
	d.dev = nil
	d.inst = nil
}
