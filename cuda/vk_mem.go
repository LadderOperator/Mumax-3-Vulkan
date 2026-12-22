//go:build vulkan

// Vulkan backend: memory allocation, slices and host<->device copies.
// Vulkan counterpart of alloc.go + slice.go (which carry //go:build !vulkan).

package cuda

import (
	"log"
	"math"
	"unsafe"

	"github.com/mumax/3/data"
	"github.com/mumax/3/timer"
	"github.com/mumax/3/util"
	"github.com/mumax/3/vulkan"
)

const sizeofFloat32 = 4 // cu.SIZEOF_FLOAT32

// Wrapper for allocation from the Vulkan memory pool, fatal exit on out of memory.
func MemAlloc(bytes int64) unsafe.Pointer {
	if vkPool == nil {
		log.Fatal("cuda.MemAlloc called before cuda.Init")
	}
	p, err := vkPool.Alloc(bytes)
	if err != nil {
		log.Fatal(err)
	}
	return p
}

// Returns a copy of in, allocated on GPU.
func GPUCopy(in *data.Slice) *data.Slice {
	s := NewSlice(in.NComp(), in.Size())
	data.Copy(s, in)
	return s
}

// Make a GPU Slice with nComp components each of size length.
func NewSlice(nComp int, size [3]int) *data.Slice {
	return newSlice(nComp, size, MemAlloc, data.GPUMemory)
}

func newSlice(nComp int, size [3]int, alloc func(int64) unsafe.Pointer, memType int8) *data.Slice {
	data.EnableGPU(memFree, memFreeHost, MemCpy, MemCpyDtoH, MemCpyHtoD)
	length := prod(size)
	bytes := int64(length) * sizeofFloat32
	ptrs := make([]unsafe.Pointer, nComp)
	for c := range ptrs {
		ptrs[c] = alloc(bytes)
		if err := vkPool.Memset(ptrs[c], 0, bytes); err != nil {
			panic(err)
		}
	}
	return data.SliceFromPtrs(size, memType, ptrs)
}

// --- wrappers for data.EnableGPU arguments ---

func memFree(ptr unsafe.Pointer) {
	if vkPool != nil {
		vkPool.Free(ptr)
	}
}

func memFreeHost(ptr unsafe.Pointer) {
	// Host memory is Go-owned; nothing to do on Vulkan.
	_ = ptr
}

func MemCpyDtoH(dst, src unsafe.Pointer, bytes int64) {
	timer.Start("memcpyDtoH")
	if vkPool.Policy() == vulkan.PolicyMapped {
		// Direct host read of unified memory: wait for prior kernels first.
		Sync()
	}
	// Staged DtoH records its copy into the open batch and Syncs once, so
	// the prior kernels and the readback share one submit/wait.
	if err := vkPool.DtoH(unsafe.Slice((*byte)(dst), int(bytes)), src); err != nil {
		panic(err)
	}
	timer.Stop("memcpyDtoH")
}

func MemCpyHtoD(dst, src unsafe.Pointer, bytes int64) {
	Sync() // sync previous kernels: an in-flight writer could corrupt the fill
	timer.Start("memcpyHtoD")
	if err := vkPool.HtoD(dst, unsafe.Slice((*byte)(src), int(bytes))); err != nil {
		panic(err)
	}
	// No trailing Sync: the write completes before returning (see above).
	timer.Stop("memcpyHtoD")
}

// MemCpy copies device memory to device memory. This used to round-trip
// through the host (DtoH + HtoD + two queue drains), which on an APU cost
// ~400 MB/s in the read direction plus two ioctls; it is now a single
// vkCmdCopyBuffer on the dispatch ring — asynchronous, no host involvement.
// Ordering: later queue work sees the copy; host readers drain via Sync.
func MemCpy(dst, src unsafe.Pointer, bytes int64) {
	timer.Start("memcpy")
	if err := vkPool.Copy(dst, src, bytes); err != nil {
		panic(err)
	}
	timer.Stop("memcpy")
}

// Memset sets the Slice's components to the specified values.
func Memset(s *data.Slice, val ...float32) {
	// Dispatches are asynchronous: drain the queue before overwriting the
	// slice, or an in-flight kernel could write after the fill (same
	// reasoning as MemCpyHtoD's leading Sync).
	Sync()
	if Synchronous { // debug
		timer.Start("memset")
	}
	util.Argument(len(val) == s.NComp())
	for c, v := range val {
		bytes := int64(s.Len()) * sizeofFloat32
		bits := math.Float32bits(v)
		// GPU-side fill: avoids allocating a host buffer as large as the
		// field (up to ~1 GiB per component at 8192^2).
		if err := vkPool.Fill(s.DevPtr(c), bits, bytes); err != nil {
			panic(err)
		}
	}
	if Synchronous { // debug
		Sync()
		timer.Stop("memset")
	}
}

// Set all elements of all components to zero.
func Zero(s *data.Slice) {
	Memset(s, make([]float32, s.NComp())...)
}

// zero1_async zeroes a 1-component slice. Vulkan counterpart of the CUDA
// version (cu.MemsetD32Async on stream0).
//
// The CUDA version is a stream-ordered memset; the equivalent here is a
// compute-shader zero-fill on the same ring, which stays queue-ordered with
// the surrounding work (the demag convolution's pad/FFT kernels) and needs
// no host sync. A host-side fill (Memset) would force a vkQueueWaitIdle per
// call — ~37µs × 6 per BackwardEuler step on the demag hot path.
func zero1_async(dst *data.Slice) {
	n := dst.Len()
	if n == 0 {
		return
	}
	prog := vkLoad("vkzero", 1, 4, 64)
	pb := newPush(4)
	pb.u32(uint32(n))
	vkRun(prog, []unsafe.Pointer{dst.DevPtr(0)}, pb.b, 64, n)
}

func SetCell(s *data.Slice, comp int, ix, iy, iz int, value float32) {
	SetElem(s, comp, s.Index(ix, iy, iz), value)
}

func SetElem(s *data.Slice, comp int, index int, value float32) {
	f := value
	dst := unsafe.Pointer(uintptr(s.DevPtr(comp)) + uintptr(index)*sizeofFloat32)
	MemCpyHtoD(dst, unsafe.Pointer(&f), sizeofFloat32)
}

func GetElem(s *data.Slice, comp int, index int) float32 {
	var f float32
	src := unsafe.Pointer(uintptr(s.DevPtr(comp)) + uintptr(index)*sizeofFloat32)
	MemCpyDtoH(unsafe.Pointer(&f), src, sizeofFloat32)
	return f
}

func GetCell(s *data.Slice, comp, ix, iy, iz int) float32 {
	return GetElem(s, comp, s.Index(ix, iy, iz))
}
