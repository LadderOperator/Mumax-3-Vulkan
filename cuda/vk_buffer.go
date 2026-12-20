//go:build vulkan

// Vulkan backend: pool of re-usable GPU buffers.
// Vulkan counterpart of buffer.go (which carries //go:build !vulkan).

package cuda

import (
	"log"
	"unsafe"

	"github.com/mumax/3/data"
)

var (
	buf_pool  = make(map[int][]unsafe.Pointer) // pool of GPU buffers indexed by size
	buf_check = make(map[uintptr]struct{})     // checks if pointer originates here to avoid unintended recycle
)

const buf_max = 100 // maximum number of buffers to allocate (detect memory leak early)

// Returns a GPU slice for temporary use. To be returned to the pool with Recycle
func Buffer(nComp int, size [3]int) *data.Slice {
	if Synchronous {
		Sync()
	}

	ptrs := make([]unsafe.Pointer, nComp)

	// re-use as many buffers as possible from our stack
	N := prod(size)
	pool := buf_pool[N]
	nFromPool := iMin(nComp, len(pool))
	for i := 0; i < nFromPool; i++ {
		ptrs[i] = pool[len(pool)-i-1]
	}
	buf_pool[N] = pool[:len(pool)-nFromPool]

	// allocate as much new memory as needed
	for i := nFromPool; i < nComp; i++ {
		if len(buf_check) >= buf_max {
			log.Panic("too many buffers in use, possible memory leak")
		}
		ptrs[i] = MemAlloc(int64(sizeofFloat32 * N))
		buf_check[uintptr(ptrs[i])] = struct{}{} // mark this pointer as mine
	}

	return data.SliceFromPtrs(size, data.GPUMemory, ptrs)
}

// Returns a buffer obtained from Buffer to the pool.
func Recycle(s *data.Slice) {
	if s == nil {
		return
	}
	if Synchronous {
		Sync()
	}

	N := s.Len()
	pool := buf_pool[N]
	// put each component buffer back on the stack
	for i := 0; i < s.NComp(); i++ {
		ptr := s.DevPtr(i)
		if ptr == nil {
			continue
		}
		if _, ok := buf_check[uintptr(ptr)]; !ok {
			log.Panic("recycle: was not obtained with Buffer")
		}
		// NB: the entry is deliberately NOT removed from buf_check, matching
		// the CUDA backend: a recycled buffer can be recycled again.
		pool = append(pool, ptr)
	}
	s.Disable() // make it unusable, protect against accidental use after recycle
	buf_pool[N] = pool
}

// Frees all buffers. Called after mesh resize.
func FreeBuffers() {
	Sync()
	for _, ptrs := range buf_pool {
		for _, ptr := range ptrs {
			vkPool.Free(ptr)
			ptr = nil
		}
	}
	buf_pool = make(map[int][]unsafe.Pointer)
	buf_check = make(map[uintptr]struct{})
}
