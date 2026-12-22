package vulkan

/*
#include <vulkan/vulkan.h>
#include <stdlib.h>
#include <string.h>

// Compute/transfer memory barrier between batched commands. Commands recorded
// into the same command buffer do not automatically make an earlier shader's
// writes visible to a later shader/transfer; one barrier per operation keeps
// the batched chain equivalent to the previous one-submit-per-kernel path.
static void vk_cmd_mem_barrier(VkCommandBuffer cmd) {
    VkMemoryBarrier mb;
    memset(&mb, 0, sizeof(mb));
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                       VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    VkPipelineStageFlags stages = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                  VK_PIPELINE_STAGE_TRANSFER_BIT;
    vkCmdPipelineBarrier(cmd, stages, stages, 0, 1, &mb, 0, NULL, 0, NULL);
}
*/
import "C"
import (
	"fmt"
	"sync"
	"sync/atomic"
	"unsafe"

	"github.com/mumax/3/timer"
)

// cgo pointer rule: a Go pointer must not appear anywhere inside the memory of
// a pointer argument, and Vulkan structs are full of pointers (pNext, pCode,
// pBindings, pPoolSizes, pBufferInfo, ...). Every such struct handed to Vulkan
// therefore lives in C memory, zeroed (C.malloc leaves pNext et al. as garbage,
// which makes the driver dereference wild pointers). zalloc() does that.
//
// Sizes are computed with unsafe.Sizeof on the Go mirror of each C struct;
// cgo guarantees the layouts match.

// Program is a compiled compute pipeline: SPIR-V module + descriptor set
// layout + pipeline. Bindings are storage buffers (set 0, binding 0..n-1),
// matching the layout used by the ported mumax3 kernels.
//
// Each program owns a ring of device.ringSize descriptor sets (indexed by
// ring slot), so a bind is just a vkUpdateDescriptorSets — no per-dispatch
// set allocation. Sets are reused only after the ring fence of their slot
// has signalled (see Device.Dispatch).
type Program struct {
	dev      *Device
	mod      C.VkShaderModule
	setLay   C.VkDescriptorSetLayout
	layout   C.VkPipelineLayout
	pipe     C.VkPipeline
	nBinding int
	pushSize uint32

	// Descriptor-set cache: mumax3 re-binds the same buffer combinations on
	// every step, so keep one immutable VkDescriptorSet per distinct binding
	// signature instead of calling vkUpdateDescriptorSets per dispatch.
	descMu          sync.Mutex
	descCache       map[uint64][]*descEntry
	cacheEpoch      uint64
	descPools       []C.VkDescriptorPool
	curDescPool     C.VkDescriptorPool
	curDescPoolUsed int

	// writeArr / infoArr are preallocated C-memory arrays (nBinding entries)
	// reused when a new descriptor set is created.
	writeArr   unsafe.Pointer
	infoArr    unsafe.Pointer
	setLaySlot unsafe.Pointer
}

// descriptor-set cache sizing: each pool holds this many sets; more pools are
// created on demand as new binding combinations appear (e.g. on mesh resize).
const descSetsPerPool = 256

type bufferKey struct {
	handle C.VkBuffer
	off    uint64
	size   uint64
}

type descEntry struct {
	keys []bufferKey
	set  C.VkDescriptorSet
}

// sizeof[T] returns the byte size of a cgo mirror of a C struct, for allocation.
func sizeof[T any]() int { return int(unsafe.Sizeof(*new(T))) }

// carray allocates zeroed C memory for a slice of n elements of type T.
func carray[T any](n int) (unsafe.Pointer, []T) {
	sz := int(unsafe.Sizeof(*new(T))) * n
	p := zalloc(sz)
	return p, unsafe.Slice((*T)(p), n)
}

// NewProgram compiles `glsl` and builds a compute pipeline exposing `nBinding`
// storage-buffer bindings. `pushSize` is the size in bytes of the push-constant
// block (0 means the shader uses none).
func (d *Device) NewProgram(glsl string, nBinding int, pushSize uint32) (*Program, error) {
	spv, err := CompileCompute(glsl, "main")
	if err != nil {
		return nil, err
	}
	p := &Program{dev: d, nBinding: nBinding, pushSize: pushSize}

	// --- SPIR-V image: copy into C memory so nothing Go-resident is exposed ---
	spvBytes := make([]byte, len(spv)*4)
	for i, w := range spv {
		spvBytes[i*4] = byte(w)
		spvBytes[i*4+1] = byte(w >> 8)
		spvBytes[i*4+2] = byte(w >> 16)
		spvBytes[i*4+3] = byte(w >> 24)
	}
	cspv := C.malloc(C.size_t(len(spvBytes)))
	defer C.free(cspv)
	copy(unsafe.Slice((*byte)(cspv), len(spvBytes)), spvBytes)

	// --- shader module ---
	smi := (*C.VkShaderModuleCreateInfo)(zalloc(sizeof[C.VkShaderModuleCreateInfo]()))
	defer C.free(unsafe.Pointer(smi))
	smi.sType = C.VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO
	smi.codeSize = C.size_t(len(spvBytes))
	smi.pCode = (*C.uint32_t)(cspv)
	if r := C.vkCreateShaderModule(d.dev, smi, nil, &p.mod); r != C.VK_SUCCESS {
		return nil, fmt.Errorf("vkCreateShaderModule: %d", int32(r))
	}

	// --- descriptor set layout: nBinding storage buffers at set 0 ---
	sli := (*C.VkDescriptorSetLayoutCreateInfo)(zalloc(sizeof[C.VkDescriptorSetLayoutCreateInfo]()))
	defer C.free(unsafe.Pointer(sli))
	sli.sType = C.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO
	bp, bindings := carray[C.VkDescriptorSetLayoutBinding](nBinding)
	defer C.free(bp)
	for i := 0; i < nBinding; i++ {
		bindings[i].binding = C.uint32_t(i)
		bindings[i].descriptorType = C.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
		bindings[i].descriptorCount = 1
		bindings[i].stageFlags = C.VK_SHADER_STAGE_COMPUTE_BIT
	}
	sli.bindingCount = C.uint32_t(nBinding)
	sli.pBindings = &bindings[0]
	if r := C.vkCreateDescriptorSetLayout(d.dev, sli, nil, &p.setLay); r != C.VK_SUCCESS {
		return nil, fmt.Errorf("vkCreateDescriptorSetLayout: %d", int32(r))
	}

	// --- pipeline layout: descriptor set (+ push constant range if used) ---
	pli := (*C.VkPipelineLayoutCreateInfo)(zalloc(sizeof[C.VkPipelineLayoutCreateInfo]()))
	defer C.free(unsafe.Pointer(pli))
	pli.sType = C.VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO
	csetLay := (*C.VkDescriptorSetLayout)(zalloc(sizeof[C.VkDescriptorSetLayout]()))
	defer C.free(unsafe.Pointer(csetLay))
	*csetLay = p.setLay
	pli.setLayoutCount = 1
	pli.pSetLayouts = csetLay
	// NOTE: omitting this range was bug #1 in the C harness — push constants
	// then read undefined values.
	if pushSize > 0 {
		pcr := (*C.VkPushConstantRange)(zalloc(sizeof[C.VkPushConstantRange]()))
		defer C.free(unsafe.Pointer(pcr))
		pcr.stageFlags = C.VK_SHADER_STAGE_COMPUTE_BIT
		pcr.offset = 0
		pcr.size = C.uint(pushSize)
		pli.pushConstantRangeCount = 1
		pli.pPushConstantRanges = pcr
	}
	if r := C.vkCreatePipelineLayout(d.dev, pli, nil, &p.layout); r != C.VK_SUCCESS {
		return nil, fmt.Errorf("vkCreatePipelineLayout: %d", int32(r))
	}

	// --- compute pipeline ---
	stage := (*C.VkPipelineShaderStageCreateInfo)(zalloc(sizeof[C.VkPipelineShaderStageCreateInfo]()))
	defer C.free(unsafe.Pointer(stage))
	stage.sType = C.VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO
	stage.stage = C.VK_SHADER_STAGE_COMPUTE_BIT
	stage.module = p.mod
	name := C.CString("main")
	defer C.free(unsafe.Pointer(name))
	stage.pName = name

	ci := (*C.VkComputePipelineCreateInfo)(zalloc(sizeof[C.VkComputePipelineCreateInfo]()))
	defer C.free(unsafe.Pointer(ci))
	ci.sType = C.VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO
	ci.stage = *stage
	ci.layout = p.layout
	if r := C.vkCreateComputePipelines(d.dev, nil, 1, ci, nil, &p.pipe); r != C.VK_SUCCESS {
		return nil, fmt.Errorf("vkCreateComputePipelines: %d", int32(r))
	}

	// Preallocated descriptor-update arrays, reused when a new cached
	// descriptor set is created. Descriptor pools are created lazily by
	// allocDescriptorSetLocked.
	p.writeArr, _ = carray[C.VkWriteDescriptorSet](nBinding)
	p.infoArr, _ = carray[C.VkDescriptorBufferInfo](nBinding)
	p.setLaySlot = zalloc(sizeof[C.VkDescriptorSetLayout]())
	*(*C.VkDescriptorSetLayout)(p.setLaySlot) = p.setLay

	return p, nil
}

// Binding is one storage buffer plus the descriptor set it lives in.
type Binding struct {
	buf *Buffer
	set C.VkDescriptorSet
}

// Bindings is the set of buffers bound to a program: all buffers share a
// single cached descriptor set (set 0, binding 0..n-1).
//
// The descriptor set is owned by the program's descriptor cache, immutable
// once created, so Free() does not release it; it can be reused by later
// dispatches and multiple batches in flight simultaneously.
type Bindings struct {
	set   C.VkDescriptorSet
	dev   *Device
	bs    []*Binding
	owned bool
}

// ringWaitSlot blocks until the fence of `slot` signals and resets it.
// Called with ringMu held.
func (d *Device) ringWaitSlot(slot int) error {
	*(*C.VkFence)(d.waitSlot) = d.ringFence[slot]
	if r := C.vkWaitForFences(d.dev, 1, (*C.VkFence)(d.waitSlot), C.VK_TRUE,
		C.uint64_t(0xFFFFFFFFFFFFFFFF)); r != C.VK_SUCCESS {
		return fmt.Errorf("vkWaitForFences: %d", int32(r))
	}
	C.vkResetFences(d.dev, 1, (*C.VkFence)(d.waitSlot))
	d.ringPend[slot] = false
	return nil
}

// invalidateBindCache marks all programs' cached descriptor sets stale. Called
// when a VkBuffer is actually destroyed, so no cached descriptor keeps
// pointing at a freed buffer handle.
func (d *Device) invalidateBindCache() {
	atomic.AddUint64(&d.bindEpoch, 1)
}

// updateDescriptors fills the program's preallocated C arrays and issues one
// vkUpdateDescriptorSets for `set`.
func (p *Program) updateDescriptors(set C.VkDescriptorSet, bufs []*Buffer) {
	ws := unsafe.Slice((*C.VkWriteDescriptorSet)(p.writeArr), p.nBinding)
	infos := unsafe.Slice((*C.VkDescriptorBufferInfo)(p.infoArr), p.nBinding)
	for i := 0; i < p.nBinding; i++ {
		infos[i].buffer = bufs[i].handle
		// descOff is zero for whole-block views; sub-block views
		// (MemPool.Bindable) carry the relative offset of the token inside
		// the block.
		infos[i].offset = C.VkDeviceSize(bufs[i].descOff)
		infos[i]._range = C.VkDeviceSize(bufs[i].size)

		ws[i].sType = C.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET
		ws[i].dstSet = set
		ws[i].dstBinding = C.uint32_t(i)
		ws[i].descriptorType = C.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
		ws[i].descriptorCount = 1
		ws[i].pBufferInfo = &infos[i]
	}
	C.vkUpdateDescriptorSets(p.dev.dev, C.uint32_t(p.nBinding),
		(*C.VkWriteDescriptorSet)(p.writeArr), 0, nil)
}

func (p *Program) newDescPoolLocked() error {
	var pi C.VkDescriptorPoolCreateInfo
	pi.sType = C.VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO
	pi.maxSets = C.uint32_t(descSetsPerPool)
	poolSize := (*C.VkDescriptorPoolSize)(zalloc(sizeof[C.VkDescriptorPoolSize]()))
	defer C.free(unsafe.Pointer(poolSize))
	poolSize._type = C.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
	poolSize.descriptorCount = C.uint32_t(p.nBinding * descSetsPerPool)
	pi.poolSizeCount = 1
	pi.pPoolSizes = poolSize
	var pool C.VkDescriptorPool
	if r := C.vkCreateDescriptorPool(p.dev.dev, &pi, nil, &pool); r != C.VK_SUCCESS {
		return fmt.Errorf("vkCreateDescriptorPool: %d", int32(r))
	}
	p.descPools = append(p.descPools, pool)
	p.curDescPool = pool
	p.curDescPoolUsed = 0
	return nil
}

func (p *Program) allocDescriptorSetLocked() (C.VkDescriptorSet, error) {
	if p.curDescPool == nil || p.curDescPoolUsed >= descSetsPerPool {
		if err := p.newDescPoolLocked(); err != nil {
			return nil, err
		}
	}
	ai := (*C.VkDescriptorSetAllocateInfo)(zalloc(sizeof[C.VkDescriptorSetAllocateInfo]()))
	defer C.free(unsafe.Pointer(ai))
	ai.sType = C.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO
	ai.descriptorPool = p.curDescPool
	ai.descriptorSetCount = 1
	ai.pSetLayouts = (*C.VkDescriptorSetLayout)(p.setLaySlot)
	var set C.VkDescriptorSet
	if r := C.vkAllocateDescriptorSets(p.dev.dev, ai, &set); r != C.VK_SUCCESS {
		return nil, fmt.Errorf("vkAllocateDescriptorSets: %d", int32(r))
	}
	p.curDescPoolUsed++
	return set, nil
}

// hashBufferKey hashes a binding signature (handles + offsets + sizes).
func hashBufferKey(bufs []*Buffer) (uint64, []bufferKey) {
	keys := make([]bufferKey, len(bufs))
	const fnvOffset = uint64(14695981039346656037)
	const fnvPrime = uint64(1099511628211)
	h := fnvOffset
	mix := func(x uint64) {
		h ^= x
		h *= fnvPrime
	}
	for i, b := range bufs {
		k := bufferKey{handle: b.handle, off: b.descOff, size: b.size}
		keys[i] = k
		mix(uint64(uintptr(unsafe.Pointer(b.handle))))
		mix(k.off)
		mix(k.size)
	}
	return h, keys
}

func sameBufferKeys(a, b []bufferKey) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// descriptorSet returns the cached immutable descriptor set for this exact
// list of buffers, creating and populating one on a cache miss.
func (p *Program) descriptorSet(bufs []*Buffer) (C.VkDescriptorSet, error) {
	p.descMu.Lock()
	defer p.descMu.Unlock()

	epoch := atomic.LoadUint64(&p.dev.bindEpoch)
	if p.descCache == nil || p.cacheEpoch != epoch {
		p.descCache = make(map[uint64][]*descEntry)
		p.cacheEpoch = epoch
	}
	h, keys := hashBufferKey(bufs)
	for _, e := range p.descCache[h] {
		if sameBufferKeys(e.keys, keys) {
			return e.set, nil
		}
	}
	set, err := p.allocDescriptorSetLocked()
	if err != nil {
		return nil, err
	}
	p.updateDescriptors(set, bufs)
	p.descCache[h] = append(p.descCache[h], &descEntry{keys: keys, set: set})
	return set, nil
}

// Bind allocates one buffer per size and binds them.
func (p *Program) Bind(sizes []uint64) (*Bindings, error) {
	if len(sizes) != p.nBinding {
		return nil, fmt.Errorf("Bind: got %d sizes, program has %d bindings", len(sizes), p.nBinding)
	}
	bufs := make([]*Buffer, len(sizes))
	for i, sz := range sizes {
		buf, err := p.dev.Alloc(sz)
		if err != nil {
			p.freeBuffers(bufs)
			return nil, err
		}
		bufs[i] = buf
	}
	out, err := p.bindBuffers(bufs)
	if err != nil {
		p.freeBuffers(bufs)
		return nil, err
	}
	out.owned = true
	return out, nil
}

// bindBuffers resolves (or creates) the cached descriptor set for bufs.
func (p *Program) bindBuffers(bufs []*Buffer) (*Bindings, error) {
	timer.Start("vkBind")
	defer timer.Stop("vkBind")
	set, err := p.descriptorSet(bufs)
	if err != nil {
		return nil, err
	}
	out := &Bindings{dev: p.dev, bs: make([]*Binding, len(bufs)), set: set}
	for i, b := range bufs {
		out.bs[i] = &Binding{buf: b, set: set}
	}
	return out, nil
}

// BindBuffers binds caller-supplied buffers instead of allocating new ones.
//
// This is what the arena path needs: mumax3's cuda.MemAlloc hands out pointers
// that are already backed by GPU memory, and the program must use those rather
// than making fresh allocations.
func (p *Program) BindBuffers(bufs []*Buffer) (*Bindings, error) {
	if len(bufs) != p.nBinding {
		return nil, fmt.Errorf("BindBuffers: got %d buffers, program has %d bindings",
			len(bufs), p.nBinding)
	}
	// owned stays false: the buffers belong to the caller (e.g. an Arena)
	// and must survive Free().
	return p.bindBuffers(bufs)
}

func (p *Program) freeBuffers(bufs []*Buffer) {
	for _, x := range bufs {
		if x != nil {
			x.Free()
		}
	}
}

// Free releases the underlying buffer.
func (b *Binding) Free() { b.buf.Free() }

// Get returns the i-th buffer binding.
func (b *Bindings) Get(i int) *Binding { return b.bs[i] }

// Free releases the buffers of an owned Bindings; ring descriptor sets are
// not released here (they belong to the program's ring and are overwritten
// on reuse, which the ring fence orders after any in-flight dispatch).
//
// Owned buffers may still be referenced by asynchronous dispatches, so the
// device is drained before they are destroyed.
func (b *Bindings) Free() {
	if b == nil {
		return
	}
	if b.owned {
		if b.dev != nil {
			b.dev.Sync()
		}
		for _, x := range b.bs {
			if x != nil {
				x.Free()
			}
		}
	}
	b.bs = nil
	b.dev = nil
}

// Upload copies host bytes into buffer i.
func (b *Bindings) Upload(i int, data []byte) error { return b.bs[i].buf.dev.Upload(b.bs[i].buf, data) }

// Download copies buffer i back to the host.
func (b *Bindings) Download(i int) ([]byte, error) { return b.bs[i].buf.dev.Download(b.bs[i].buf) }

// maxBatchOps bounds how many kernels/copies are recorded into one command
// buffer before it is submitted asynchronously. Keeps a long solver loop from
// growing one command buffer without bound while still amortising a submit +
// fence across a whole timestep (typical LLG step: 15-25 kernels).
const maxBatchOps = 256

// maxBatchWork bounds the estimated number of elements processed by one
// batch. On Windows a single command buffer that keeps the GPU busy longer
// than the WDDM TDR delay (~2 s) is killed with VK_ERROR_DEVICE_LOST, which
// happened on slow integrated GPUs at 8192² when a whole timestep was batched.
// 256M elements is comfortably under the limit on the slowest device but
// still lets small grids batch hundreds of kernels.
const maxBatchWork = 256 << 20

// beginBatchLocked returns the currently-open command buffer, opening the
// next ring slot if none is open. Caller must hold ringMu.
func (d *Device) beginBatchLocked() (int, C.VkCommandBuffer, error) {
	if !d.batchOpen {
		slot := d.ringIdx
		if d.ringPend[slot] {
			if err := d.ringWaitSlot(slot); err != nil {
				return 0, nil, err
			}
		}
		d.ringIdx = (slot + 1) % d.ringN

		cmd := d.ringCmds[slot]
		if r := C.vkResetCommandBuffer(cmd, 0); r != C.VK_SUCCESS {
			return 0, nil, fmt.Errorf("vkResetCommandBuffer: %d", int32(r))
		}
		var bgi C.VkCommandBufferBeginInfo
		bgi.sType = C.VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO
		if r := C.vkBeginCommandBuffer(cmd, &bgi); r != C.VK_SUCCESS {
			return 0, nil, fmt.Errorf("vkBeginCommandBuffer: %d", int32(r))
		}
		d.batchSlot = slot
		d.batchOpen = true
		d.batchOps = 0
		d.batchWork = 0
	}
	return d.batchSlot, d.ringCmds[d.batchSlot], nil
}

// flushBatchLocked ends and submits the open batch. Caller must hold ringMu.
// If wait is true it blocks for this batch's fence; otherwise it returns as
// soon as the submission is queued (GPU runs while host records the next).
func (d *Device) flushBatchLocked(wait bool) error {
	if !d.batchOpen {
		return nil
	}
	slot := d.batchSlot
	cmd := d.ringCmds[slot]
	if r := C.vkEndCommandBuffer(cmd); r != C.VK_SUCCESS {
		return fmt.Errorf("vkEndCommandBuffer: %d", int32(r))
	}
	d.batchOpen = false
	d.batchSlot = 0
	d.batchOps = 0
	d.batchWork = 0

	si := (*C.VkSubmitInfo)(unsafe.Add(d.submitInfo,
		uintptr(slot)*unsafe.Sizeof(C.VkSubmitInfo{})))
	if r := C.vkQueueSubmit(d.queue, 1, si, d.ringFence[slot]); r != C.VK_SUCCESS {
		return fmt.Errorf("vkQueueSubmit: %d (slot=%d ops=%d work=%d)", int32(r), slot, d.batchOps, d.batchWork)
	}
	d.ringPend[slot] = true
	if wait {
		return d.ringWaitSlot(slot)
	}
	return nil
}

// finishOpLocked closes one recorded operation with a compute/transfer memory
// barrier (so the next batched command sees its writes) and accounts for it,
// flushing the batch when either operation count or estimated work is large.
// Caller must hold ringMu; slot is the batch slot returned by beginBatchLocked.
func (d *Device) finishOpLocked(slot int, work uint64) error {
	C.vk_cmd_mem_barrier(d.ringCmds[slot])
	d.batchOps++
	d.batchWork += work
	if d.batchOps >= maxBatchOps || d.batchWork >= maxBatchWork {
		return d.flushBatchLocked(false)
	}
	return nil
}

// Dispatch appends the program dispatch to the open command buffer: binds the
// pipeline and cached descriptor set, optionally pushes constants, and
// dispatches `groups` workgroups of `local` invocations each.
//
// Recording is asynchronous; Sync()/cuda.Sync()/host copies flush and wait.
func (d *Device) Dispatch(prog *Program, bnd *Bindings, push []byte, local, groups [3]uint32) error {
	timer.Start("vkDispatch")
	defer timer.Stop("vkDispatch")
	d.ringMu.Lock()
	defer d.ringMu.Unlock()

	slot, cmd, err := d.beginBatchLocked()
	if err != nil {
		return err
	}

	C.vkCmdBindPipeline(cmd, C.VK_PIPELINE_BIND_POINT_COMPUTE, prog.pipe)

	// Descriptor-set handle is a plain value; passing its address is the
	// established pattern (the driver copies it during the call).
	C.vkCmdBindDescriptorSets(cmd, C.VK_PIPELINE_BIND_POINT_COMPUTE, prog.layout,
		0, 1, &bnd.set, 0, nil)

	if len(push) > 0 {
		C.vkCmdPushConstants(cmd, prog.layout, C.VK_SHADER_STAGE_COMPUTE_BIT,
			0, C.uint(len(push)), unsafe.Pointer(&push[0]))
	}

	C.vkCmdDispatch(cmd, C.uint(groups[0]), C.uint(groups[1]), C.uint(groups[2]))
	work := uint64(groups[0]) * uint64(groups[1]) * uint64(groups[2]) *
		uint64(local[0]) * uint64(local[1]) * uint64(local[2])
	return d.finishOpLocked(slot, work)
}

// CopyBufferAsync appends one vkCmdCopyBuffer (src -> dst, n bytes at each
// buffer's descOff) to the open batch. Both buffers must have been created
// with transfer usage (pool blocks and Device.Alloc buffers both have).
func (d *Device) CopyBufferAsync(dst, src *Buffer, n uint64) error {
	if n == 0 {
		return nil
	}
	timer.Start("vkCopy")
	defer timer.Stop("vkCopy")
	d.ringMu.Lock()
	defer d.ringMu.Unlock()

	slot, cmd, err := d.beginBatchLocked()
	if err != nil {
		return err
	}
	rc := copyRegionSlot(C.VkDeviceSize(src.descOff), C.VkDeviceSize(dst.descOff),
		C.VkDeviceSize(n))
	defer C.free(rc)
	C.vkCmdCopyBuffer(cmd, src.handle, dst.handle, 1, (*C.VkBufferCopy)(rc))
	return d.finishOpLocked(slot, n/4)
}

// FillBufferAsync appends a fill of `size` bytes of dst starting at byte
// `offset` with a repeating 32-bit word, using vkCmdFillBuffer. `size` must
// be a positive multiple of 4.
func (d *Device) FillBufferAsync(dst *Buffer, offset, size uint64, value uint32) error {
	if size == 0 {
		return nil
	}
	if size%4 != 0 {
		return fmt.Errorf("FillBufferAsync: size %d is not a multiple of 4", size)
	}
	timer.Start("vkFill")
	defer timer.Stop("vkFill")
	d.ringMu.Lock()
	defer d.ringMu.Unlock()

	slot, cmd, err := d.beginBatchLocked()
	if err != nil {
		return err
	}
	C.vkCmdFillBuffer(cmd, dst.handle, C.VkDeviceSize(offset+dst.descOff),
		C.VkDeviceSize(size), C.uint32_t(value))
	return d.finishOpLocked(slot, size/4)
}

// DispatchGrid dispatches covering N elements with the shader's local size.
func (d *Device) DispatchGrid(prog *Program, bnd *Bindings, push []byte, localSize, N uint32) error {
	g := (N + localSize - 1) / localSize
	return d.Dispatch(prog, bnd, push, [3]uint32{localSize, 1, 1}, [3]uint32{g, 1, 1})
}

// Destroy releases the program's GPU resources.
func (p *Program) Destroy() {
	if p == nil || p.dev == nil {
		return
	}
	p.dev.Sync()
	p.descMu.Lock()
	for _, pool := range p.descPools {
		C.vkDestroyDescriptorPool(p.dev.dev, pool, nil)
	}
	p.descPools = nil
	p.curDescPool = nil
	p.descCache = nil
	p.descMu.Unlock()
	C.free(p.writeArr)
	C.free(p.infoArr)
	C.free(p.setLaySlot)
	C.vkDestroyPipeline(p.dev.dev, p.pipe, nil)
	C.vkDestroyPipelineLayout(p.dev.dev, p.layout, nil)
	C.vkDestroyDescriptorSetLayout(p.dev.dev, p.setLay, nil)
	C.vkDestroyShaderModule(p.dev.dev, p.mod, nil)
	p.dev = nil
}
