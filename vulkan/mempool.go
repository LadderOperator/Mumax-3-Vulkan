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
	"os"
	"strconv"
	"sync"
	"unsafe"
)

// MemPool is the Vulkan counterpart of mumax3's cuda.MemAlloc. It hands out
// opaque tokens standing in for CUDA device pointers, and interprets them in
// the five functions mumax3 injects through data.EnableGPU().
//
// There is no shared region: every Alloc is its own dedicated VkDeviceMemory
// (the llama.cpp "no pool" model). The driver's single-allocation ceiling
// (VkPhysicalDeviceMaintenance3Properties::maxMemoryAllocationSize, e.g.
// 4GiB-64KiB on Intel iGPUs) therefore applies per field, not to the whole
// working set — a simulation whose fields each fit in one allocation can use
// a total working set far larger than that ceiling. Allocations are lazily
// paged on unified memory, so reserving address space costs no physical RAM
// until the field is actually written.
//
// Two policies, chosen at runtime from device capabilities:
//
//   - PolicyMapped (APU / integrated, or a discrete card with Resizable BAR):
//     each allocation is DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT and the token
//     IS a real host address. HtoD/DtoH are plain memcpy.
//
//   - PolicyStaged (discrete card with no usable host-visible VRAM window):
//     each allocation is DEVICE_LOCAL memory the host cannot dereference, and
//     the token is synthetic (carved from a PROT_NONE reservation). HtoD/DtoH
//     go through a host-visible staging buffer plus vkCmdCopyBuffer, matching
//     CUDA's cudaMemcpy semantics.
//
// Both are invisible to mumax3. data.Slice never dereferences these pointers —
// it only passes them to the injected functions — so the encoding is free and
// the engine ports unchanged either way.
type MemPool struct {
	dev    *Device
	policy MemPolicy
	mu     sync.Mutex

	// entries maps each allocation's token (mapped host pointer, or synthetic
	// address for the staged policy) to its dedicated VkBuffer + VkDeviceMemory.
	entries map[uintptr]*poolEntry
	used    uint64 // sum of aligned allocation sizes
	total   uint64 // optional soft budget; 0 = unlimited

	// freeList caches freed buffers for reuse by size. Reusing a buffer keeps
	// its token stable, which mumax3's buf_check leak detector relies on (it
	// counts distinct allocation tokens and assumes freed ones get reused, as
	// CUDA's cuMemAlloc does). Bounded by freeCacheCap; beyond that, frees are
	// destroyed instead of cached.
	freeList     map[uint64][]*poolEntry
	cachedBytes  uint64
	freeCacheCap uint64

	stage *Arena // staging area, PolicyStaged only

	// Synthetic token space for the staged policy: a PROT_NONE reservation
	// giving tokens stable, arithmetic-friendly addresses. GetElem/SetElem
	// offset a token by index*4 and resolve must land back in the same
	// allocation, so tokens need a contiguous, non-dereferenceable space.
	tokenBase  unsafe.Pointer
	tokenBump  uint64
	tokenSpace uint64
}

// poolEntry is one dedicated allocation: a VkBuffer bound to its own
// VkDeviceMemory, plus the token that stands in for a CUDA device pointer.
type poolEntry struct {
	buf  *Buffer        // VkBuffer + dedicated VkDeviceMemory (data at offset 0)
	size uint64         // aligned allocation size
	base unsafe.Pointer // token: mapped host pointer (mapped) or synthetic address (staged)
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

// stagedTokenSpace is the size of the synthetic-token reservation for the
// staged policy. It is virtual address space only (PROT_NONE / MEM_RESERVE),
// so reserving a large range costs nothing physical; 1 TiB far exceeds any
// realistic working set.
const stagedTokenSpace = 1 << 40

// NewMemPool creates a memory pool, choosing a policy from the device's
// capabilities unless force overrides it. totalBytes is an optional soft
// budget (0 = unlimited): Alloc fails once the summed allocation sizes exceed
// it. There is no shared region any more — each Alloc is a dedicated
// VkDeviceMemory — so a working set larger than any single allocation's
// ceiling is fine.
func NewMemPool(d *Device, totalBytes uint64, force *MemPolicy) (*MemPool, error) {
	p := d.DetectPolicy()
	if force != nil {
		p = *force
	}

	m := &MemPool{
		dev:          d,
		policy:       p,
		entries:      make(map[uintptr]*poolEntry),
		freeList:     make(map[uint64][]*poolEntry),
		total:        totalBytes,
		freeCacheCap: freeCacheCap(),
	}

	if p == PolicyStaged {
		st, err := NewArena(d, stageChunk)
		if err != nil {
			return nil, fmt.Errorf("mempool(staging): %w", err)
		}
		m.stage = st
		m.tokenSpace = stagedTokenSpace
		m.tokenBase = reserveAddrSpace(m.tokenSpace)
		if m.tokenBase == nil {
			st.Close()
			return nil, errors.New("mempool(staged): could not reserve token address space")
		}
	}
	return m, nil
}

// freeCacheCap returns the maximum bytes the free-list buffer cache may hold.
// Freed buffers are cached for reuse so their tokens stay stable (mumax3's
// buf_check leak detector counts distinct allocation tokens and assumes freed
// ones are reused, as CUDA's cuMemAlloc does). MUMAX3_VK_FREECACHE_MB overrides
// the default of 1 GiB. The cache is naturally bounded by peak usage; this cap
// is a safety net against pathological alloc/free churn.
func freeCacheCap() uint64 {
	mb := uint64(1024)
	if v := os.Getenv("MUMAX3_VK_FREECACHE_MB"); v != "" {
		if n, err := strconv.ParseUint(v, 10, 64); err == nil {
			mb = n
		}
	}
	return mb << 20
}

// Policy reports the active policy.
func (m *MemPool) Policy() MemPolicy { return m.policy }

// Used returns bytes handed out (sum of aligned allocation sizes).
func (m *MemPool) Used() uint64 {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.used
}

// State returns the pool's current accounting for diagnostics: bytes in active
// allocations, bytes held in the free-list cache, and the live allocation count.
func (m *MemPool) State() (used, cached uint64, entries int) {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.used, m.cachedBytes, len(m.entries)
}

// LogState prints the pool's memory accounting with a descriptive label.
// No-op unless MUMAX3_VK_MEMLOG is set.
func (m *MemPool) LogState(label string) {
	used, cached, entries := m.State()
	LogMem("%s: pool used=%s free-cache=%s live-allocs=%d", label, humanBytes(used), humanBytes(cached), entries)
}

// DrainFreeCache destroys every buffer held in the free-list cache, returning
// their VkDeviceMemory to the driver. Called on mesh resize: buffers cached at
// the old grid size will never be reused at the new size, so holding them only
// inflates peak VRAM at the moment the next (larger) size is loaded.
func (m *MemPool) DrainFreeCache() {
	m.mu.Lock()
	defer m.mu.Unlock()
	n := 0
	var released uint64
	for _, list := range m.freeList {
		for _, e := range list {
			m.destroyEntry(e)
			n++
			released += e.size
		}
	}
	m.freeList = make(map[uint64][]*poolEntry)
	m.cachedBytes = 0
	LogMem("drain free-cache: %d buffers, %s released to driver", n, humanBytes(released))
}

// Alloc carves out a dedicated allocation and returns its token. Each call is
// its own VkDeviceMemory, so there is no shared capacity to run out of — only
// the optional soft budget total, and the driver's per-allocation ceiling.
func (m *MemPool) Alloc(bytes int64) (unsafe.Pointer, error) {
	if bytes <= 0 {
		return nil, errors.New("MemPool: non-positive size")
	}
	sz := alignUp(uint64(bytes), arenaAlign)

	m.mu.Lock()
	defer m.mu.Unlock()
	if m.total > 0 && m.used+sz > m.total {
		return nil, fmt.Errorf("MemPool: budget exhausted (need %d, used %d of %d)", sz, m.used, m.total)
	}
	// Reuse a freed buffer of exactly this size when available. This keeps the
	// token stable across alloc/free cycles (buf_check) and avoids churning
	// VkDeviceMemory. The buffer remains dedicated — only its lifetime is
	// extended, never shared with another live allocation.
	if free := m.freeList[sz]; len(free) > 0 {
		e := free[len(free)-1]
		m.freeList[sz] = free[:len(free)-1]
		m.cachedBytes -= e.size
		m.entries[uintptr(e.base)] = e
		m.used += e.size
		if MemLogEnabled() && e.size >= memLogAllocThreshold {
			LogMem("Alloc reuse %s (free-cache hit)", humanBytes(e.size))
		}
		return e.base, nil
	}
	buf, token, err := m.allocStandalone(sz)
	if err != nil {
		return nil, err
	}
	m.entries[uintptr(token)] = &poolEntry{buf: buf, size: sz, base: token}
	m.used += sz
	if MemLogEnabled() && sz >= memLogAllocThreshold {
		LogMem("Alloc new %s (pool used=%s free-cache=%s)", humanBytes(sz), humanBytes(m.used), humanBytes(m.cachedBytes))
	}
	return token, nil
}

// allocStandalone creates one dedicated VkBuffer + VkDeviceMemory. For the
// mapped policy it persistently maps the memory and returns the host pointer
// as the token; for the staged policy it returns a synthetic token carved from
// the PROT_NONE reservation.
func (m *MemPool) allocStandalone(sz uint64) (*Buffer, unsafe.Pointer, error) {
	d := m.dev
	var ci C.VkBufferCreateInfo
	ci.sType = C.VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO
	ci.size = C.VkDeviceSize(sz)
	ci.usage = C.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
		C.VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
		C.VK_BUFFER_USAGE_TRANSFER_DST_BIT
	ci.sharingMode = C.VK_SHARING_MODE_EXCLUSIVE

	var buf C.VkBuffer
	if r := C.vkCreateBuffer(d.dev, &ci, nil, &buf); r != C.VK_SUCCESS {
		return nil, nil, fmt.Errorf("mempool: vkCreateBuffer(size=%d): %d", sz, int32(r))
	}
	var req C.VkMemoryRequirements
	C.vkGetBufferMemoryRequirements(d.dev, buf, &req)

	want := C.VkMemoryPropertyFlags(C.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
	if m.policy == PolicyMapped {
		want = C.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | C.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
	}
	idx := d.findMemType(uint32(req.memoryTypeBits), want, uint64(req.size))

	var mi C.VkMemoryAllocateInfo
	mi.sType = C.VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO
	mi.allocationSize = req.size
	mi.memoryTypeIndex = C.uint32_t(idx)
	var mem C.VkDeviceMemory
	if r := C.vkAllocateMemory(d.dev, &mi, nil, &mem); r != C.VK_SUCCESS {
		C.vkDestroyBuffer(d.dev, buf, nil)
		return nil, nil, fmt.Errorf("mempool: vkAllocateMemory(size=%d,type=%d): %d "+
			"(one allocation cannot exceed the driver's per-allocation limit; "+
			"this field may be too large for a single buffer)",
			req.size, idx, int32(r))
	}
	if r := C.vkBindBufferMemory(d.dev, buf, mem, 0); r != C.VK_SUCCESS {
		C.vkFreeMemory(d.dev, mem, nil)
		C.vkDestroyBuffer(d.dev, buf, nil)
		return nil, nil, fmt.Errorf("mempool: vkBindBufferMemory: %d", int32(r))
	}
	b := &Buffer{handle: buf, mem: mem, size: uint64(req.size), dev: d}

	if m.policy == PolicyMapped {
		var p unsafe.Pointer
		if r := C.vkMapMemory(d.dev, mem, 0, C.VkDeviceSize(req.size), 0, &p); r != C.VK_SUCCESS {
			C.vkFreeMemory(d.dev, mem, nil)
			C.vkDestroyBuffer(d.dev, buf, nil)
			return nil, nil, fmt.Errorf("mempool: vkMapMemory: %d", int32(r))
		}
		return b, p, nil
	}
	// Staged: synthetic token carved from the PROT_NONE reservation.
	if m.tokenBase == nil || m.tokenBump+sz > m.tokenSpace {
		C.vkFreeMemory(d.dev, mem, nil)
		C.vkDestroyBuffer(d.dev, buf, nil)
		return nil, nil, errors.New("mempool(staged): token address space exhausted")
	}
	token := unsafe.Pointer(uintptr(m.tokenBase) + uintptr(m.tokenBump))
	m.tokenBump += sz
	return b, token, nil
}

// resolveLocked finds the allocation containing tok and the byte offset of tok
// within it. tok may be an allocation's exact token or point inside it
// (GetElem/SetElem offset a component pointer by index). The caller must hold
// m.mu.
func (m *MemPool) resolveLocked(tok unsafe.Pointer, length uint64) (*poolEntry, uint64, error) {
	t := uintptr(tok)
	if e, ok := m.entries[t]; ok {
		if length > e.size {
			return nil, 0, errors.New("MemPool: copy extends past allocation")
		}
		return e, 0, nil
	}
	for base, e := range m.entries {
		if t >= base && t-base < uintptr(e.size) {
			rel := uint64(t - base)
			if rel+length > e.size {
				return nil, 0, errors.New("MemPool: copy extends past allocation")
			}
			return e, rel, nil
		}
	}
	return nil, 0, errors.New("MemPool: pointer not owned here")
}

// resolve is resolveLocked with locking.
func (m *MemPool) resolve(tok unsafe.Pointer, length uint64) (*poolEntry, uint64, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.resolveLocked(tok, length)
}

// Bindable returns a shader-binding view covering [tok, tok+length).
//
// The returned view addresses exactly the requested range: a token pointing
// inside an allocation gets descOff = relative offset, so a BindBuffers
// descriptor starts at the token, not at the allocation start. The view is
// pool-owned; Free() on it is a no-op.
//
// length <= 0 binds from the token to the end of the containing allocation. The
// kernel glue uses this: a k_*_async call carries no buffer sizes, and the
// allocation always covers at least the data the caller allocated, so a
// descriptor range reaching the allocation end is sound (shaders stay within
// their logical bounds via their own guards).
func (m *MemPool) Bindable(tok unsafe.Pointer, length int64) (*Buffer, error) {
	// Validate the token lives in an allocation (length 1 is always in range).
	e, rel, err := m.resolve(tok, 1)
	if err != nil {
		return nil, err
	}
	if length <= 0 {
		length = int64(e.size - rel)
	} else if rel+uint64(length) > e.size {
		return nil, errors.New("MemPool: Bindable: range extends past allocation")
	}
	return &Buffer{
		handle:     e.buf.handle,
		mem:        e.buf.mem,
		offset:     0,
		descOff:    rel,
		size:       uint64(length),
		dev:        m.dev,
		arenaOwned: true,
	}, nil
}

// Free releases an allocation.
//
// Dispatches are asynchronous, so a kernel may still be writing this memory
// when it is freed. Drain the queue before unmapping and destroying the
// buffer; frees are rare (slice destruction, resize), so the wait is fine.
func (m *MemPool) Free(tok unsafe.Pointer) {
	m.mu.Lock()
	defer m.mu.Unlock()
	e, _, err := m.resolveLocked(tok, 1)
	if err != nil {
		return // not ours: already freed, or a foreign pointer
	}
	if m.dev != nil {
		m.dev.Sync()
	}
	delete(m.entries, uintptr(e.base))
	if m.used >= e.size {
		m.used -= e.size
	} else {
		m.used = 0
	}
	// Cache the buffer for reuse (keeps its token stable for buf_check) unless
	// the cache is full, in which case release it back to the driver.
	if m.cachedBytes+e.size <= m.freeCacheCap {
		m.freeList[e.size] = append(m.freeList[e.size], e)
		m.cachedBytes += e.size
	} else {
		m.destroyEntry(e)
	}
}

// destroyEntry releases a buffer's VkDeviceMemory and VkBuffer (unmapping it
// first for the mapped policy). Used when the free cache is full or the pool
// is closing.
func (m *MemPool) destroyEntry(e *poolEntry) {
	d := m.dev.dev
	if m.policy == PolicyMapped {
		C.vkUnmapMemory(d, e.buf.mem)
	}
	C.vkDestroyBuffer(d, e.buf.handle, nil)
	C.vkFreeMemory(d, e.buf.mem, nil)
	m.dev.invalidateBindCache()
}

// HtoD copies host bytes into a token.
func (m *MemPool) HtoD(dst unsafe.Pointer, data []byte) error {
	if len(data) == 0 {
		return nil
	}
	if m.policy == PolicyMapped {
		// A token may point inside an allocation (GetElem/SetElem offset a
		// component pointer by index). Copy at the token address, not at the
		// allocation start.
		if _, _, err := m.resolve(dst, uint64(len(data))); err != nil {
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
		if _, _, err := m.resolve(src, uint64(len(dst))); err != nil {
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

// Fill writes a repeating 32-bit pattern into n bytes starting at tok using
// vkCmdFillBuffer on the GPU queue. No host-side temporary buffer is created
// (the old implementation allocated one as large as the target, which doubled
// peak RAM on unified-memory iGPUs). n must be a multiple of 4.
func (m *MemPool) Fill(tok unsafe.Pointer, bits uint32, n int64) error {
	if n <= 0 {
		return nil
	}
	if n%4 != 0 {
		return errors.New("MemPool.Fill: size is not a multiple of 4")
	}
	e, rel, err := m.resolve(tok, uint64(n))
	if err != nil {
		return err
	}
	return m.dev.FillBufferAsync(e.buf, rel, uint64(n), bits)
}

// Memset fills a block with a repeating byte pattern, without materialising a
// full-size host buffer.
func (m *MemPool) Memset(tok unsafe.Pointer, v byte, n int64) error {
	if n <= 0 {
		return nil
	}
	word := uint32(v) * 0x01010101
	if n%4 == 0 {
		return m.Fill(tok, word, n)
	}
	// Fill the 4-byte-aligned prefix on the GPU, then copy the <4-byte tail.
	aligned := n - n%4
	if aligned > 0 {
		if err := m.Fill(tok, word, aligned); err != nil {
			return err
		}
	}
	tail := [3]byte{v, v, v}
	return m.HtoD(unsafe.Pointer(uintptr(tok)+uintptr(aligned)), tail[:n-aligned])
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
	e, rel, err := m.resolve(tok, uint64(len(data)))
	if err != nil {
		return err
	}
	dbuf := e.buf

	// HtoD still uses a standalone copy command buffer with an immediate
	// wait, so flush any pending batch first to keep queue order. DtoH
	// instead records its copy into the open batch and Syncs once, so prior
	// kernels and the readback share a single submit/wait.
	if toDevice {
		m.dev.syncIfPending()
	}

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
			err = m.copyBuffer(dbuf, rel+uint64(off), sbuf, len(ch), true)
			m.stage.Free(sbuf)
			if err != nil {
				return err
			}
			continue
		}

		dstView, err := m.stage.BufferOf(sbuf)
		if err != nil {
			m.stage.Free(sbuf)
			return err
		}
		srcView := &Buffer{
			handle:     dbuf.handle,
			mem:        dbuf.mem,
			offset:     dbuf.offset,
			descOff:    dbuf.descOff + rel + uint64(off),
			size:       uint64(len(ch)),
			dev:        m.dev,
			arenaOwned: true,
		}
		if err := m.dev.CopyBufferAsync(dstView, srcView, uint64(len(ch))); err != nil {
			m.stage.Free(sbuf)
			return err
		}
		m.dev.Sync()
		copy(data[off:off+len(ch)], stage)
		m.stage.Free(sbuf)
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

// Close releases every allocation, the staging arena, and the token
// reservation. Outstanding tokens become invalid.
func (m *MemPool) Close() {
	if m == nil || m.dev == nil {
		return
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	m.dev.Sync() // drain before unmapping/freeing
	for _, e := range m.entries {
		m.destroyEntry(e)
	}
	m.entries = make(map[uintptr]*poolEntry)
	for _, list := range m.freeList {
		for _, e := range list {
			m.destroyEntry(e)
		}
	}
	m.freeList = make(map[uint64][]*poolEntry)
	m.cachedBytes = 0
	m.used = 0
	if m.stage != nil {
		m.stage.Close()
	}
	if m.tokenBase != nil {
		releaseAddrSpace(m.tokenBase, m.tokenSpace)
		m.tokenBase = nil
	}
	m.dev = nil
}
