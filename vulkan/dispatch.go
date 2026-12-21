package vulkan

/*
#include <vulkan/vulkan.h>
#include <stdlib.h>
#include <string.h>
*/
import "C"
import (
	"fmt"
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
	pool     C.VkDescriptorPool
	nBinding int
	pushSize uint32

	// sets[slot] is the descriptor set of ring slot `slot`.
	sets []C.VkDescriptorSet
	// writeArr / infoArr are preallocated C-memory arrays (nBinding entries)
	// reused by every vkUpdateDescriptorSets call.
	writeArr unsafe.Pointer
	infoArr  unsafe.Pointer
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

	// --- descriptor pool: one ring of sets ---
	// The shaders use a single set (set 0) holding all nBinding buffers. The
	// pool holds ringSize sets (one per ring slot) so binds never allocate.
	var pi C.VkDescriptorPoolCreateInfo
	pi.sType = C.VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO
	pi.maxSets = C.uint32_t(d.ringN)
	poolSize := (*C.VkDescriptorPoolSize)(zalloc(sizeof[C.VkDescriptorPoolSize]()))
	defer C.free(unsafe.Pointer(poolSize))
	poolSize._type = C.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
	poolSize.descriptorCount = C.uint32_t(nBinding * d.ringN)
	pi.poolSizeCount = 1
	pi.pPoolSizes = poolSize
	if r := C.vkCreateDescriptorPool(d.dev, &pi, nil, &p.pool); r != C.VK_SUCCESS {
		return nil, fmt.Errorf("vkCreateDescriptorPool: %d", int32(r))
	}

	// Allocate the whole set ring in one call.
	p.sets = make([]C.VkDescriptorSet, d.ringN)
	{
		ai := (*C.VkDescriptorSetAllocateInfo)(zalloc(sizeof[C.VkDescriptorSetAllocateInfo]()))
		defer C.free(unsafe.Pointer(ai))
		ai.sType = C.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO
		ai.descriptorPool = p.pool
		ai.descriptorSetCount = C.uint32_t(d.ringN)
		layArr, lays := carray[C.VkDescriptorSetLayout](d.ringN)
		defer C.free(layArr)
		for i := range lays {
			lays[i] = p.setLay
		}
		ai.pSetLayouts = &lays[0]
		if r := C.vkAllocateDescriptorSets(d.dev, ai, &p.sets[0]); r != C.VK_SUCCESS {
			return nil, fmt.Errorf("vkAllocateDescriptorSets(ring): %d", int32(r))
		}
	}

	// Preallocated descriptor-update arrays (filled on every bind).
	p.writeArr, _ = carray[C.VkWriteDescriptorSet](nBinding)
	p.infoArr, _ = carray[C.VkDescriptorBufferInfo](nBinding)

	return p, nil
}

// Binding is one storage buffer plus the descriptor set it lives in.
type Binding struct {
	buf *Buffer
	set C.VkDescriptorSet
}

// Bindings is the set of buffers bound to a program: all buffers share a
// single descriptor set (set 0, binding 0..n-1), which is what the ported
// mumax3 kernels declare.
//
// The descriptor set is owned by the program's ring (slot indexes it), so
// Free() does not release it; it is overwritten by the next bind of that
// slot, which the ring fence guarantees happens only after any dispatch
// using it has completed.
type Bindings struct {
	set   C.VkDescriptorSet
	slot  int
	dev   *Device
	pool  C.VkDescriptorPool
	bs    []*Binding
	owned bool
}

// acquireRingSlot returns the next ring slot, waiting for its fence if a
// dispatch still using it is in flight. ringIdx advances here so consecutive
// binds never share a slot even if the caller interleaves binds and
// dispatches.
func (d *Device) acquireRingSlot() (int, error) {
	d.ringMu.Lock()
	defer d.ringMu.Unlock()
	slot := d.ringIdx
	if d.ringPend[slot] {
		if err := d.ringWaitSlot(slot); err != nil {
			return 0, err
		}
	}
	d.ringIdx = (slot + 1) % d.ringN
	return slot, nil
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

// Bind allocates one buffer per size and binds them through the ring.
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
	out, err := p.bindRing(bufs)
	if err != nil {
		p.freeBuffers(bufs)
		return nil, err
	}
	out.owned = true
	return out, nil
}

// bindRing acquires a ring slot, points its descriptor set at bufs, and
// returns the Bindings handle.
func (p *Program) bindRing(bufs []*Buffer) (*Bindings, error) {
	timer.Start("vkBind")
	defer timer.Stop("vkBind")
	slot, err := p.dev.acquireRingSlot()
	if err != nil {
		return nil, err
	}
	set := p.sets[slot]
	out := &Bindings{dev: p.dev, pool: p.pool, bs: make([]*Binding, len(bufs)), set: set, slot: slot}
	for i, b := range bufs {
		out.bs[i] = &Binding{buf: b, set: set}
	}
	p.updateDescriptors(set, bufs)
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
	return p.bindRing(bufs)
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

// Dispatch records and submits the program once: binds the pipeline and the
// ring descriptor set, optionally pushes constants, and dispatches `groups`
// workgroups of `local` invocations each.
//
// The submission is ASYNCHRONOUS: it returns as soon as the work is queued.
// Ordering with later queue work (other dispatches, CopyBufferAsync, VkFFT)
// is guaranteed by the single queue; the host observes results through
// Sync()/cuda.Sync()/host copies, which drain the queue first. The ring slot
// of `bnd` is marked pending and only reused after its fence signals.
func (d *Device) Dispatch(prog *Program, bnd *Bindings, push []byte, local, groups [3]uint32) error {
	timer.Start("vkDispatch")
	defer timer.Stop("vkDispatch")
	d.ringMu.Lock()
	defer d.ringMu.Unlock()

	slot := bnd.slot
	if d.ringPend[slot] {
		// Defensive: the same Bindings dispatched twice in a row. Wait for
		// the first submission before re-recording its command buffer.
		if err := d.ringWaitSlot(slot); err != nil {
			return err
		}
	}

	cmd := d.ringCmds[slot]
	if r := C.vkResetCommandBuffer(cmd, 0); r != C.VK_SUCCESS {
		return fmt.Errorf("vkResetCommandBuffer: %d", int32(r))
	}
	var bgi C.VkCommandBufferBeginInfo
	bgi.sType = C.VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO
	// No ONE_TIME_SUBMIT flag: ring command buffers are reset and reused.
	if r := C.vkBeginCommandBuffer(cmd, &bgi); r != C.VK_SUCCESS {
		return fmt.Errorf("vkBeginCommandBuffer: %d", int32(r))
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

	if r := C.vkEndCommandBuffer(cmd); r != C.VK_SUCCESS {
		return fmt.Errorf("vkEndCommandBuffer: %d", int32(r))
	}

	// Pre-built per-slot submit info (C memory, pCommandBuffers already
	// points at cmdHandles[slot]).
	si := (*C.VkSubmitInfo)(unsafe.Add(d.submitInfo,
		uintptr(slot)*unsafe.Sizeof(C.VkSubmitInfo{})))
	if r := C.vkQueueSubmit(d.queue, 1, si, d.ringFence[slot]); r != C.VK_SUCCESS {
		return fmt.Errorf("vkQueueSubmit: %d", int32(r))
	}
	d.ringPend[slot] = true
	return nil
}

// CopyBufferAsync queues one vkCmdCopyBuffer (src -> dst, n bytes at each
// buffer's descOff) on the same ring, so it is ordered after all previously
// submitted work and tracked by the same fence ring. Both buffers must have
// been created with transfer usage (pool blocks and Device.Alloc buffers
// both have).
func (d *Device) CopyBufferAsync(dst, src *Buffer, n uint64) error {
	if n == 0 {
		return nil
	}
	timer.Start("vkCopy")
	defer timer.Stop("vkCopy")
	d.ringMu.Lock()
	defer d.ringMu.Unlock()

	slot := d.ringIdx
	if d.ringPend[slot] {
		if err := d.ringWaitSlot(slot); err != nil {
			return err
		}
	}
	d.ringIdx = (slot + 1) % d.ringN

	cmd := d.ringCmds[slot]
	if r := C.vkResetCommandBuffer(cmd, 0); r != C.VK_SUCCESS {
		return fmt.Errorf("vkResetCommandBuffer: %d", int32(r))
	}
	var bgi C.VkCommandBufferBeginInfo
	bgi.sType = C.VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO
	if r := C.vkBeginCommandBuffer(cmd, &bgi); r != C.VK_SUCCESS {
		return fmt.Errorf("vkBeginCommandBuffer: %d", int32(r))
	}

	rc := copyRegionSlot(C.VkDeviceSize(src.descOff), C.VkDeviceSize(dst.descOff),
		C.VkDeviceSize(n))
	defer C.free(rc)
	C.vkCmdCopyBuffer(cmd, src.handle, dst.handle, 1, (*C.VkBufferCopy)(rc))

	if r := C.vkEndCommandBuffer(cmd); r != C.VK_SUCCESS {
		return fmt.Errorf("vkEndCommandBuffer: %d", int32(r))
	}
	si := (*C.VkSubmitInfo)(unsafe.Add(d.submitInfo,
		uintptr(slot)*unsafe.Sizeof(C.VkSubmitInfo{})))
	if r := C.vkQueueSubmit(d.queue, 1, si, d.ringFence[slot]); r != C.VK_SUCCESS {
		return fmt.Errorf("vkQueueSubmit: %d", int32(r))
	}
	d.ringPend[slot] = true
	return nil
}

// FillBufferAsync fills `size` bytes of dst starting at byte `offset` with a
// repeating 32-bit word, using vkCmdFillBuffer on the dispatch ring. `size`
// must be a positive multiple of 4. Like CopyBufferAsync it is queue-ordered
// with all other work and needs no host buffer.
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

	slot := d.ringIdx
	if d.ringPend[slot] {
		if err := d.ringWaitSlot(slot); err != nil {
			return err
		}
	}
	d.ringIdx = (slot + 1) % d.ringN

	cmd := d.ringCmds[slot]
	if r := C.vkResetCommandBuffer(cmd, 0); r != C.VK_SUCCESS {
		return fmt.Errorf("vkResetCommandBuffer: %d", int32(r))
	}
	var bgi C.VkCommandBufferBeginInfo
	bgi.sType = C.VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO
	if r := C.vkBeginCommandBuffer(cmd, &bgi); r != C.VK_SUCCESS {
		return fmt.Errorf("vkBeginCommandBuffer: %d", int32(r))
	}

	C.vkCmdFillBuffer(cmd, dst.handle, C.VkDeviceSize(offset+dst.descOff),
		C.VkDeviceSize(size), C.uint32_t(value))

	if r := C.vkEndCommandBuffer(cmd); r != C.VK_SUCCESS {
		return fmt.Errorf("vkEndCommandBuffer: %d", int32(r))
	}
	si := (*C.VkSubmitInfo)(unsafe.Add(d.submitInfo,
		uintptr(slot)*unsafe.Sizeof(C.VkSubmitInfo{})))
	if r := C.vkQueueSubmit(d.queue, 1, si, d.ringFence[slot]); r != C.VK_SUCCESS {
		return fmt.Errorf("vkQueueSubmit: %d", int32(r))
	}
	d.ringPend[slot] = true
	return nil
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
	C.free(p.writeArr)
	C.free(p.infoArr)
	C.vkDestroyPipeline(p.dev.dev, p.pipe, nil)
	C.vkDestroyPipelineLayout(p.dev.dev, p.layout, nil)
	C.vkDestroyDescriptorSetLayout(p.dev.dev, p.setLay, nil)
	C.vkDestroyDescriptorPool(p.dev.dev, p.pool, nil)
	C.vkDestroyShaderModule(p.dev.dev, p.mod, nil)
	p.dev = nil
}
