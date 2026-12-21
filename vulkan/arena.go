package vulkan

/*
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <vulkan/vulkan.h>
#if defined(_WIN32)
#include <windows.h>
#elif defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#endif

// vk_reserve_addr_space reserves a range of virtual addresses without backing
// it with physical memory. Device-local (staged) arenas use it to give tokens
// stable, arithmetic-friendly addresses even though the data lives in VRAM.
//
// Windows: VirtualAlloc(MEM_RESERVE, PAGE_NOACCESS) is the direct equivalent of
// mmap(PROT_NONE, MAP_ANONYMOUS) -- both reserve address space with no physical
// backing and no file descriptor.
static void* vk_reserve_addr_space(size_t len) {
#if defined(_WIN32)
    return VirtualAlloc(NULL, len, MEM_RESERVE, PAGE_NOACCESS);
#elif defined(__unix__) || defined(__APPLE__)
    void* p = mmap(NULL, len, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return NULL;
    return p;
#else
    (void)len;
    return NULL;
#endif
}

static void vk_release_addr_space(void* p, size_t len) {
#if defined(_WIN32)
    if (p != NULL) VirtualFree(p, 0, MEM_RELEASE);
#elif defined(__unix__) || defined(__APPLE__)
    if (p != NULL) munmap(p, len);
#else
    (void)p; (void)len;
#endif
}
*/
import "C"

import (
	"errors"
	"fmt"
	"sync"
	"unsafe"
)

// Arena is one region of VkDeviceMemory carved into many sub-allocations. It
// backs MemPool and is the Vulkan counterpart of cuda.MemAlloc.
//
// A region is either *mapped* or *device-local*:
//
//   - mapped: the whole region is vkMapMemory'd, and Alloc returns a real host
//     address inside it. Used for unified memory (APU) and for staging buffers.
//   - device-local: the region is NOT mapped, because the host cannot (or must
//     not) address VRAM directly. Alloc returns a synthetic token instead.
//
// Either way every block also gets a VkBuffer bound over the same memory at an
// offset, so shaders see a proper VkBuffer: one memory block, two views.
type Arena struct {
	dev    *Device
	mem    C.VkDeviceMemory
	base   unsafe.Pointer // mapped host address, nil when device-local
	mapped bool
	total  uint64
	allocd uint64
	mu     sync.Mutex

	// tokenBase is a PROT_NONE virtual-address reservation used only in
	// device-local mode. Tokens are tokenBase+offset so pointer arithmetic
	// (cuda.GetElem offsets a component pointer by an element index) still
	// lands inside a valid mapping, without consuming physical memory.
	tokenBase unsafe.Pointer

	blocks map[uintptr]*arenaBlock // keyed by token
	free   []freeBlock
}

type arenaBlock struct {
	offset uint64
	size   uint64 // size class (rounded up)
	buf    C.VkBuffer
	token  unsafe.Pointer
}

type freeBlock struct {
	offset uint64
	size   uint64
}

// arenaAlign keeps every sub-allocation on a 256-byte boundary, satisfying the
// alignment Vulkan requests for binding a buffer at an offset.
const arenaAlign = 256

func alignUp(v, a uint64) uint64 { return (v + a - 1) / a * a }

// reserveAddrSpace reserves n bytes of virtual address space with no physical
// backing (PROT_NONE on unix, MEM_RESERVE/PAGE_NOACCESS on Windows). The
// staged MemPool uses it for synthetic device tokens: the addresses are stable
// and arithmetic-friendly (a token offset by index still lands in the same
// reservation) but must never be dereferenced by the host.
func reserveAddrSpace(n uint64) unsafe.Pointer {
	return C.vk_reserve_addr_space(C.size_t(n))
}

// releaseAddrSpace frees a reservation made by reserveAddrSpace.
func releaseAddrSpace(p unsafe.Pointer, n uint64) {
	C.vk_release_addr_space(p, C.size_t(n))
}

// NewArena maps a region of totalBytes and hands out dereferenceable pointers.
func NewArena(d *Device, totalBytes uint64) (*Arena, error) {
	return newArena(d, totalBytes, true)
}

// NewArenaDeviceLocal carves a region the host must NOT address. Transfers go
// through staging; see MemPool.
func NewArenaDeviceLocal(d *Device, totalBytes uint64) (*Arena, error) {
	return newArena(d, totalBytes, false)
}

func newArena(d *Device, totalBytes uint64, mapped bool) (*Arena, error) {
	if totalBytes == 0 {
		return nil, errors.New("Arena: zero size")
	}

	var bi C.VkBufferCreateInfo
	bi.sType = C.VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO
	bi.size = C.VkDeviceSize(totalBytes)
	bi.usage = C.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
		C.VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
		C.VK_BUFFER_USAGE_TRANSFER_DST_BIT
	bi.sharingMode = C.VK_SHARING_MODE_EXCLUSIVE

	// Probe the alignment/size requirements with a throwaway buffer.
	var probe C.VkBuffer
	if r := C.vkCreateBuffer(d.dev, &bi, nil, &probe); r != C.VK_SUCCESS {
		return nil, fmt.Errorf("arena: vkCreateBuffer: %d", int32(r))
	}
	var req C.VkMemoryRequirements
	C.vkGetBufferMemoryRequirements(d.dev, probe, &req)
	C.vkDestroyBuffer(d.dev, probe, nil)

	// Mapped regions want HOST_VISIBLE|HOST_COHERENT. Device-local regions
	// deliberately ask for DEVICE_LOCAL and let findMemType fall back if the
	// driver has nothing better.
	want := C.VkMemoryPropertyFlags(0)
	if mapped {
		want = C.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | C.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
	} else {
		want = C.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
	}
	idx := d.findMemType(uint32(req.memoryTypeBits), want, uint64(req.size))

	var mi C.VkMemoryAllocateInfo
	mi.sType = C.VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO
	mi.allocationSize = req.size
	mi.memoryTypeIndex = C.uint32_t(idx)

	var mem C.VkDeviceMemory
	if r := C.vkAllocateMemory(d.dev, &mi, nil, &mem); r != C.VK_SUCCESS {
		return nil, fmt.Errorf("arena: vkAllocateMemory(size=%d,type=%d): %d",
			req.size, idx, int32(r))
	}

	a := &Arena{
		dev:    d,
		mem:    mem,
		mapped: mapped,
		total:  uint64(req.size),
		blocks: make(map[uintptr]*arenaBlock),
	}

	if mapped {
		var p unsafe.Pointer
		if r := C.vkMapMemory(d.dev, mem, 0, req.size, 0, &p); r != C.VK_SUCCESS {
			C.vkFreeMemory(d.dev, mem, nil)
			return nil, fmt.Errorf("arena: vkMapMemory: %d", int32(r))
		}
		a.base = p
	} else {
		p := C.vk_reserve_addr_space(C.size_t(req.size))
		if p == nil {
			C.vkFreeMemory(d.dev, mem, nil)
			return nil, errors.New("arena: could not reserve token address space")
		}
		a.tokenBase = p
	}
	return a, nil
}

// Total returns the size of the region.
func (a *Arena) Total() uint64 { return a.total }

// Mapped reports whether the host can address the region directly.
func (a *Arena) Mapped() bool { return a.mapped }

// Used returns bytes handed out, counted by size class.
func (a *Arena) Used() uint64 {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.allocd
}

// makeToken derives the opaque token for a block.
//
// Mapped regions hand out the real data address. Device-local regions hand out
// an address in the PROT_NONE reservation at the same offset, so arithmetic on
// the token (as mumax3 does for GetElem/LUTPtr offsets) stays in range and
// offsetOf can decode it; the token must never be dereferenced in this mode.
func (a *Arena) makeToken(offset, size uint64) unsafe.Pointer {
	if a.mapped {
		return unsafe.Pointer(uintptr(a.base) + uintptr(offset))
	}
	return unsafe.Pointer(uintptr(a.tokenBase) + uintptr(offset))
}

// offsetOf recovers the byte offset a token points at.
//
// No alignment requirement here: a token may legitimately point *inside* a
// block (cuda.GetElem offsets a component pointer by an element index), so
// only the range is validated. Block starts are separately guaranteed aligned
// because every allocation is rounded up to arenaAlign.
func (a *Arena) offsetOf(tok unsafe.Pointer) (uint64, bool) {
	var base unsafe.Pointer
	if a.mapped {
		base = a.base
	} else {
		base = a.tokenBase
	}
	// Reject tokens below the base before doing unsigned subtraction.
	if uintptr(tok) < uintptr(base) {
		return 0, false
	}
	o := uintptr(tok) - uintptr(base)
	if uint64(o) >= a.total {
		return 0, false
	}
	return uint64(o), true
}

// Alloc carves out a sub-allocation and returns its token.
func (a *Arena) Alloc(bytes int64) (unsafe.Pointer, error) {
	if bytes <= 0 {
		return nil, errors.New("Arena: non-positive size")
	}
	size := alignUp(uint64(bytes), arenaAlign)

	a.mu.Lock()
	defer a.mu.Unlock()

	var blk arenaBlock
	found := false
	// reuse the smallest free block that fits
	for i, fb := range a.free {
		if fb.size >= size {
			blk = arenaBlock{offset: fb.offset, size: fb.size}
			a.free = append(a.free[:i], a.free[i+1:]...)
			found = true
			break
		}
	}
	if !found {
		if a.allocd+size > a.total {
			return nil, fmt.Errorf("Arena: out of space (need %d, have %d of %d used)",
				size, a.allocd, a.total)
		}
		blk.offset = a.allocd
		blk.size = size
		a.allocd += size
	}

	var ci C.VkBufferCreateInfo
	ci.sType = C.VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO
	ci.size = C.VkDeviceSize(blk.size)
	ci.usage = C.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
		C.VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
		C.VK_BUFFER_USAGE_TRANSFER_DST_BIT
	ci.sharingMode = C.VK_SHARING_MODE_EXCLUSIVE
	if r := C.vkCreateBuffer(a.dev.dev, &ci, nil, &blk.buf); r != C.VK_SUCCESS {
		return nil, fmt.Errorf("arena: vkCreateBuffer: %d", int32(r))
	}
	if r := C.vkBindBufferMemory(a.dev.dev, blk.buf, a.mem, C.VkDeviceSize(blk.offset)); r != C.VK_SUCCESS {
		C.vkDestroyBuffer(a.dev.dev, blk.buf, nil)
		return nil, fmt.Errorf("arena: vkBindBufferMemory(offset=%d): %d", blk.offset, int32(r))
	}

	blk.token = a.makeToken(blk.offset, blk.size)
	a.blocks[uintptr(blk.token)] = &blk
	return blk.token, nil
}

// lookup resolves a token to its block.
func (a *Arena) lookup(tok unsafe.Pointer) (*arenaBlock, bool) {
	b, ok := a.blocks[uintptr(tok)]
	if !ok {
		return nil, false
	}
	return b, true
}

// freeToken exists for symmetry; tokens live in a single virtual reservation
// and need no per-block cleanup.
func (a *Arena) freeToken(tok unsafe.Pointer) {}

// resolveToken maps a token (possibly offset inside a block) to its containing
// block and relative byte offset, validating that [tok, tok+length) lies inside
// that block. Relative offsets are what VkBuffer views and vkCmdCopyBuffer use.
func (a *Arena) resolveToken(tok unsafe.Pointer, length uint64) (*arenaBlock, uint64, error) {
	a.mu.Lock()
	defer a.mu.Unlock()
	if blk, ok := a.lookup(tok); ok {
		if length > blk.size {
			return nil, 0, errors.New("Arena: copy extends past block")
		}
		return blk, 0, nil
	}
	off, ok := a.offsetOf(tok)
	if !ok {
		return nil, 0, errors.New("Arena: token was not allocated here")
	}
	for _, blk := range a.blocks {
		if off >= blk.offset && off < blk.offset+blk.size {
			rel := off - blk.offset
			if rel+length > blk.size {
				return nil, 0, errors.New("Arena: copy extends past block")
			}
			return blk, rel, nil
		}
	}
	return nil, 0, errors.New("Arena: pointer not owned here")
}

// BufferOf returns the shader-side VkBuffer view of a token.
func (a *Arena) BufferOf(tok unsafe.Pointer) (*Buffer, error) {
	a.mu.Lock()
	defer a.mu.Unlock()
	blk, ok := a.lookup(tok)
	if !ok {
		return nil, errors.New("Arena: token was not allocated here")
	}
	return a.viewOf(blk), nil
}

// viewOf builds a Buffer view over an arena block.
func (a *Arena) viewOf(blk *arenaBlock) *Buffer {
	return &Buffer{handle: blk.buf, mem: a.mem, offset: blk.offset,
		size: blk.size, dev: a.dev, arenaOwned: true}
}

// BufferAt returns the VkBuffer view of the block at a byte offset.
func (a *Arena) BufferAt(offset uint64) (*Buffer, error) {
	a.mu.Lock()
	defer a.mu.Unlock()
	for _, blk := range a.blocks {
		if blk.offset == offset {
			return a.viewOf(blk), nil
		}
	}
	return nil, errors.New("Arena: no block at that offset")
}

// SubBuffer resolves a pointer that lies *inside* a block and returns a Buffer
// view of the block, so callers can address individual elements.
//
// mumax3 does exactly this in cuda.GetElem, which offsets a component pointer
// by index before copying four bytes; treating the result as a fresh
// allocation would fail.
func (a *Arena) SubBuffer(tok unsafe.Pointer) (*Buffer, error) {
	a.mu.Lock()
	defer a.mu.Unlock()
	if blk, ok := a.lookup(tok); ok {
		return a.viewOf(blk), nil
	}
	off, ok := a.offsetOf(tok)
	if !ok {
		return nil, errors.New("Arena: pointer not owned here")
	}
	for _, blk := range a.blocks {
		if off >= blk.offset && off < blk.offset+blk.size {
			return a.viewOf(blk), nil
		}
	}
	return nil, errors.New("Arena: no block contains that pointer")
}

// Free returns a block for reuse. If the block is the one most recently
// carved (it sits exactly at the bump pointer), the pointer is handed back
// and the block is not parked on the free list. Staged transfers alloc and
// free one chunk at a time (copyBuffer waits for the GPU before returning),
// so without this tail-reclaim a.allocd creeps up with every carve/free
// cycle and a later full-size chunk request fails with "out of space" even
// though the arena is effectively empty.
func (a *Arena) Free(tok unsafe.Pointer) {
	a.mu.Lock()
	defer a.mu.Unlock()
	blk, ok := a.lookup(tok)
	if !ok {
		return
	}
	delete(a.blocks, uintptr(tok))
	a.freeToken(tok)
	if blk.offset+blk.size == a.allocd {
		a.allocd = blk.offset
		return
	}
	a.free = append(a.free, freeBlock{offset: blk.offset, size: blk.size})
}

// FreeAll destroys every block view; the memory stays allocated.
func (a *Arena) FreeAll() {
	a.mu.Lock()
	defer a.mu.Unlock()
	for _, blk := range a.blocks {
		C.vkDestroyBuffer(a.dev.dev, blk.buf, nil)
	}
	a.blocks = make(map[uintptr]*arenaBlock)
}

// Close unmaps and frees the region. Outstanding tokens become invalid.
func (a *Arena) Close() {
	if a == nil || a.dev == nil {
		return
	}
	a.FreeAll()
	d := a.dev.dev
	C.vkDeviceWaitIdle(d)
	if a.mapped {
		C.vkUnmapMemory(d, a.mem)
	} else if a.tokenBase != nil {
		C.vk_release_addr_space(a.tokenBase, C.size_t(a.total))
		a.tokenBase = nil
	}
	C.vkFreeMemory(d, a.mem, nil)
	a.dev = nil
}

// Slice exposes the mapped region as a byte slice. Only valid when Mapped().
func (a *Arena) Slice() []byte {
	if !a.mapped {
		return nil
	}
	return unsafe.Slice((*byte)(a.base), int(a.total))
}
