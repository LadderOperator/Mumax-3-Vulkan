package vulkan

/*
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>
*/
import "C"

import (
	"errors"
	"fmt"
	"sync"
	"unsafe"
)

// MemPool is the Vulkan counterpart of mumax3's cuda.MemAlloc. It hands out
// opaque tokens standing in for CUDA device pointers, and interprets them in
// the five functions mumax3 injects through data.EnableGPU().
//
// Two policies, chosen at runtime from device capabilities:
//
//   - PolicyMapped (APU / integrated, or a discrete card with Resizable BAR):
//     data lives in one large DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT region
//     and the token IS a real host address. HtoD/DtoH are plain memcpy.
//
//   - PolicyStaged (discrete card with no usable host-visible VRAM window):
//     data lives in DEVICE_LOCAL memory the host cannot dereference, and the
//     token is synthetic. HtoD/DtoH go through a host-visible staging buffer
//     plus vkCmdCopyBuffer, matching CUDA's cudaMemcpy semantics.
//
// Both are invisible to mumax3. data.Slice never dereferences these pointers —
// it only passes them to the injected functions — so the encoding is free and
// the engine ports unchanged either way.
type MemPool struct {
	dev    *Device
	policy MemPolicy
	mu     sync.Mutex

	region *Arena // data
	total  uint64
	used   uint64

	stage *Arena // staging area, PolicyStaged only
}

// MemPolicy selects how host<->device transfers are performed.
type MemPolicy int

const (
	// PolicyMapped keeps data in memory the host can address directly.
	PolicyMapped MemPolicy = iota
	// PolicyStaged keeps data in device-local memory and copies via staging.
	PolicyStaged
)

func (p MemPolicy) String() string {
	switch p {
	case PolicyMapped:
		return "mapped (host-visible)"
	case PolicyStaged:
		return "staged (device-local + staging copies)"
	}
	return "unknown"
}

// DetectPolicy reports whether the device offers a memory type that is at once
// device-local, host-visible and host-coherent — i.e. unified memory. That is
// what makes the mapped policy possible; without it we must stage.
//
// The check has to look at VkMemoryType.propertyFlags, NOT VkMemoryHeap.flags:
// heap flags only ever carry VK_MEMORY_HEAP_DEVICE_LOCAL_BIT, so testing them
// for HOST_VISIBLE can never succeed and would silently force every APU onto
// the slow staged path. Device-locality comes from the type's heapIndex.
func (d *Device) DetectPolicy() MemPolicy {
	var props C.VkPhysicalDeviceMemoryProperties
	C.vkGetPhysicalDeviceMemoryProperties(d.phys, &props)

	const want = C.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
		C.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
		C.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT

	for i := C.uint32_t(0); i < props.memoryTypeCount; i++ {
		f := C.VkMemoryPropertyFlags(props.memoryTypes[i].propertyFlags)
		if f&want != want {
			continue
		}
		// confirm the backing heap is device-local
		heap := props.memoryTypes[i].heapIndex
		if heap >= props.memoryHeapCount {
			continue
		}
		if C.VkMemoryHeapFlags(props.memoryHeaps[heap].flags)&C.VK_MEMORY_HEAP_DEVICE_LOCAL_BIT == 0 {
			continue
		}
		return PolicyMapped
	}
	return PolicyStaged
}

// stageChunk is the largest host<->device transfer done in one vkCmdCopyBuffer.
// Larger transfers are split across it.
const stageChunk = 4 << 20 // 4 MiB

// NewMemPool creates a pool of about totalBytes, choosing a policy from the
// device's capabilities unless force overrides it.
func NewMemPool(d *Device, totalBytes uint64, force *MemPolicy) (*MemPool, error) {
	p := d.DetectPolicy()
	if force != nil {
		p = *force
	}

	m := &MemPool{dev: d, policy: p, total: totalBytes}

	if p == PolicyMapped {
		a, err := NewArena(d, totalBytes)
		if err != nil {
			return nil, fmt.Errorf("mempool(mapped): %w", err)
		}
		m.region = a
		return m, nil
	}

	a, err := NewArenaDeviceLocal(d, totalBytes)
	if err != nil {
		return nil, fmt.Errorf("mempool(staged): %w", err)
	}
	m.region = a

	st, err := NewArena(d, stageChunk)
	if err != nil {
		return nil, fmt.Errorf("mempool(staging): %w", err)
	}
	m.stage = st
	return m, nil
}

// Policy reports the active policy.
func (m *MemPool) Policy() MemPolicy { return m.policy }

// Total returns the configured capacity.
func (m *MemPool) Total() uint64 { return m.total }

// Used returns bytes handed out, counted by size class.
func (m *MemPool) Used() uint64 {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.used
}

// Alloc carves out a block and returns its token.
func (m *MemPool) Alloc(bytes int64) (unsafe.Pointer, error) {
	if bytes <= 0 {
		return nil, errors.New("MemPool: non-positive size")
	}
	sz := alignUp(uint64(bytes), arenaAlign)

	m.mu.Lock()
	defer m.mu.Unlock()
	if m.used+sz > m.total {
		return nil, fmt.Errorf("MemPool: out of space (need %d, used %d of %d)", sz, m.used, m.total)
	}
	tok, err := m.region.Alloc(bytes)
	if err != nil {
		return nil, err
	}
	m.used += sz
	return tok, nil
}

// BufferOf returns the shader-side VkBuffer view of a token.
//
// SubBuffer rather than BufferOf: mumax3 offsets component pointers before
// copying (see cuda.GetElem), so the token may point inside a block rather
// than at its start.
func (m *MemPool) BufferOf(tok unsafe.Pointer) (*Buffer, error) {
	return m.region.SubBuffer(tok)
}

// Bindable returns a shader-binding view covering [tok, tok+length).
//
// Unlike BufferOf, the returned view addresses exactly the requested range:
// a token pointing inside a block gets descOff = relative offset, so a
// BindBuffers descriptor starts at the token, not at the block start. The
// view is arena-owned; Free() on it is a no-op.
//
// length <= 0 binds from the token to the end of the containing block. The
// kernel glue uses this: a k_*_async call carries no buffer sizes, and the
// block always covers at least the data the caller allocated, so a
// descriptor range reaching the block end is sound (shaders stay within
// their logical bounds via their own guards).
func (m *MemPool) Bindable(tok unsafe.Pointer, length int64) (*Buffer, error) {
	// Validate the token lives in a block (length 1 is always in range).
	blk, rel, err := m.region.resolveToken(tok, 1)
	if err != nil {
		return nil, err
	}
	if length <= 0 {
		length = int64(blk.size - rel)
	} else if rel+uint64(length) > blk.size {
		return nil, errors.New("MemPool: Bindable: range extends past block")
	}
	return &Buffer{
		handle:     blk.buf,
		mem:        m.region.mem,
		offset:     blk.offset + rel,
		descOff:    rel,
		size:       uint64(length),
		dev:        m.dev,
		arenaOwned: true,
	}, nil
}

// Free returns a block for reuse.
//
// Dispatches are asynchronous, so a kernel may still be writing this block
// when it is freed (and the memory handed to the next allocation). Drain the
// queue before returning the block to the free list; frees are rare (slice
// destruction, resize), so the wait is acceptable.
func (m *MemPool) Free(tok unsafe.Pointer) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.dev != nil {
		m.dev.Sync()
	}
	sz := uint64(arenaAlign)
	if b, ok := m.region.lookup(tok); ok {
		sz = b.size
	}
	m.region.Free(tok) // takes the region's own lock; no reverse ordering exists
	if m.used >= sz {
		m.used -= sz
	} else {
		m.used = 0
	}
}

// HtoD copies host bytes into a token.
func (m *MemPool) HtoD(dst unsafe.Pointer, data []byte) error {
	if len(data) == 0 {
		return nil
	}
	if m.policy == PolicyMapped {
		// A token may point inside a block (GetElem/SetElem offset a
		// component pointer by index). Copy at the token address, not at the
		// block start.
		if _, _, err := m.region.resolveToken(dst, uint64(len(data))); err != nil {
			return err
		}
		C.memcpy(dst, unsafe.Pointer(&data[0]), C.size_t(len(data)))
		return nil
	}
	return m.copyTo(dst, data)
}

// DtoH copies a token's contents into a host slice.
func (m *MemPool) DtoH(dst []byte, src unsafe.Pointer) error {
	if len(dst) == 0 {
		return nil
	}
	if m.policy == PolicyMapped {
		if _, _, err := m.region.resolveToken(src, uint64(len(dst))); err != nil {
			return err
		}
		C.memcpy(unsafe.Pointer(&dst[0]), src, C.size_t(len(dst)))
		return nil
	}
	return m.copyFrom(src, dst)
}

// Copy copies bytes from one token to another, entirely on the GPU
// (vkCmdCopyBuffer on the dispatch ring). This is the GPU->GPU path behind
// data.Copy / cuda.MemCpy: no host round-trip, no queue drain.
//
// Asynchronous like dispatch: the copy is ordered after all previously
// submitted work on the queue (so it sees their results and its results are
// seen by later queue work); host observers drain via Sync as usual.
func (m *MemPool) Copy(dst, src unsafe.Pointer, bytes int64) error {
	if bytes <= 0 {
		return nil
	}
	dbuf, err := m.Bindable(dst, bytes)
	if err != nil {
		return err
	}
	sbuf, err := m.Bindable(src, bytes)
	if err != nil {
		return err
	}
	return m.dev.CopyBufferAsync(dbuf, sbuf, uint64(bytes))
}

// Memset fills a block with a repeating byte pattern.
func (m *MemPool) Memset(tok unsafe.Pointer, v byte, n int64) error {
	if n <= 0 {
		return nil
	}
	pattern := make([]byte, stageChunk)
	for i := range pattern {
		pattern[i] = v
	}
	data := make([]byte, n)
	for off := 0; off < int(n); off += len(pattern) {
		ch := pattern
		if rem := int(n) - off; rem < len(ch) {
			ch = ch[:rem]
		}
		copy(data[off:], ch)
	}
	return m.HtoD(tok, data)
}

// copyTo moves host bytes into a device-local block via staging.
func (m *MemPool) copyTo(dst unsafe.Pointer, data []byte) error {
	return m.transfer(dst, data, true)
}

// copyFrom moves a device-local block's contents into host bytes via staging.
func (m *MemPool) copyFrom(src unsafe.Pointer, data []byte) error {
	return m.transfer(src, data, false)
}

// transfer performs one chunked, staged host<->device copy.
func (m *MemPool) transfer(tok unsafe.Pointer, data []byte, toDevice bool) error {
	blk, rel, err := m.region.resolveToken(tok, uint64(len(data)))
	if err != nil {
		return err
	}
	dbuf := m.region.viewOf(blk)

	for off := 0; off < len(data); off += stageChunk {
		ch := data[off:]
		if len(ch) > stageChunk {
			ch = ch[:stageChunk]
		}

		// Stage through the host-visible arena. The slot must be released
		// before the next chunk, so this is an explicit Free, not a defer:
		// deferring inside the loop would pile up allocations and exhaust
		// the staging arena on the second iteration.
		sbuf, err := m.stage.Alloc(int64(len(ch)))
		if err != nil {
			return fmt.Errorf("staging alloc: %w", err)
		}

		// sbuf is the allocated block's host address: Arena.Alloc hands out
		// base+offset for a mapped region, so host access must go through sbuf.
		// Slice() would return the whole-arena base -- a different address whenever
		// the block does not start at offset 0 -- desynchronising the host copy
		// from the GPU copy (copyBuffer uses BufferOf(stok), i.e. the block).
		stage := unsafe.Slice((*byte)(sbuf), len(ch))
		if toDevice {
			copy(stage, ch)
		}

		err = m.copyBuffer(dbuf, rel+uint64(off), sbuf, len(ch), toDevice)
		m.stage.Free(sbuf)
		if err != nil {
			return err
		}

		if !toDevice {
			copy(data[off:off+len(ch)], stage)
		}
	}
	return nil
}

// copyBuffer issues one vkCmdCopyBuffer between a region block and staging.
func (m *MemPool) copyBuffer(dbuf *Buffer, doff uint64, stok unsafe.Pointer, n int, toDevice bool) error {
	sbuf, err := m.stage.BufferOf(stok)
	if err != nil {
		return err
	}

	src, dst := dbuf.handle, sbuf.handle
	srcOff, dstOff := C.VkDeviceSize(doff), C.VkDeviceSize(0)
	if toDevice {
		src, dst = sbuf.handle, dbuf.handle
		srcOff, dstOff = C.VkDeviceSize(0), C.VkDeviceSize(doff)
	}

	var cba C.VkCommandBufferAllocateInfo
	cba.sType = C.VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO
	cba.commandPool = m.dev.pool
	cba.level = C.VK_COMMAND_BUFFER_LEVEL_PRIMARY
	cba.commandBufferCount = 1
	var cmd C.VkCommandBuffer
	if r := C.vkAllocateCommandBuffers(m.dev.dev, &cba, &cmd); r != C.VK_SUCCESS {
		return fmt.Errorf("vkAllocateCommandBuffers: %d", int32(r))
	}
	defer C.vkFreeCommandBuffers(m.dev.dev, m.dev.pool, 1, &cmd)

	var bgi C.VkCommandBufferBeginInfo
	bgi.sType = C.VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO
	bgi.flags = C.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
	if r := C.vkBeginCommandBuffer(cmd, &bgi); r != C.VK_SUCCESS {
		return fmt.Errorf("vkBeginCommandBuffer: %d", int32(r))
	}
	rc := (*C.VkBufferCopy)(copyRegionSlot(srcOff, dstOff, C.VkDeviceSize(n)))
	defer C.free(unsafe.Pointer(rc))
	C.vkCmdCopyBuffer(cmd, src, dst, 1, rc)
	if r := C.vkEndCommandBuffer(cmd); r != C.VK_SUCCESS {
		return fmt.Errorf("vkEndCommandBuffer: %d", int32(r))
	}

	sip := zalloc(sizeof[C.VkSubmitInfo]())
	defer C.free(sip)
	si := (*C.VkSubmitInfo)(sip)
	si.sType = C.VK_STRUCTURE_TYPE_SUBMIT_INFO
	si.commandBufferCount = 1
	cmdSlot := zalloc(sizeof[C.VkCommandBuffer]())
	defer C.free(cmdSlot)
	*(*C.VkCommandBuffer)(cmdSlot) = cmd
	si.pCommandBuffers = (*C.VkCommandBuffer)(cmdSlot)
	if r := C.vkQueueSubmit(m.dev.queue, 1, si, nil); r != C.VK_SUCCESS {
		return fmt.Errorf("vkQueueSubmit: %d", int32(r))
	}
	C.vkQueueWaitIdle(m.dev.queue)
	return nil
}

// copyRegionSlot builds a VkBufferCopy in C memory.
func copyRegionSlot(srcOff, dstOff C.VkDeviceSize, size C.VkDeviceSize) unsafe.Pointer {
	p := zalloc(sizeof[C.VkBufferCopy]())
	c := (*C.VkBufferCopy)(p)
	c.srcOffset = srcOff
	c.dstOffset = dstOff
	c.size = size
	return p
}

// Close releases every region.
func (m *MemPool) Close() {
	if m == nil || m.dev == nil {
		return
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.region != nil {
		m.region.Close()
	}
	if m.stage != nil {
		m.stage.Close()
	}
	m.dev = nil
}
