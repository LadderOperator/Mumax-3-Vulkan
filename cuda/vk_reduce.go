//go:build vulkan

// Vulkan backend: reductions (Sum, Dot, MaxAbs, ...).
// Vulkan counterpart of reduce.go (which carries //go:build !vulkan because
// it uses cu and cgo).
//
// Sum/Dot use a two-stage reduction: the kernel writes one partial per
// workgroup slot and the host adds them up. The max-style kernels still
// combine block partials on the GPU with an integer atomic max over the
// float bit pattern (CUDA's atomicFmaxabs trick), which needs no extension.

package cuda

import (
	"math"
	"unsafe"

	"github.com/mumax/3/data"
	"github.com/mumax/3/util"
)

// Sum of all elements (two-stage: per-workgroup partials, summed on the host).
func Sum(in *data.Slice) float32 {
	util.Argument(in.NComp() == 1)
	out := reducePartials()
	k_reducesum_async(in.DevPtr(0), out, 0, in.Len(), reducecfg)
	s := sumPartials(out)
	reduceBuffers <- out
	return s
}

// Dot product (two-stage: per-workgroup partials, summed on the host).
func Dot(a, b *data.Slice) float32 {
	nComp := a.NComp()
	util.Argument(nComp == b.NComp())
	out := reducePartials()
	var total float32
	// not async over components; each call overwrites the partial slots, so
	// drain them into the host accumulator before launching the next one
	for c := 0; c < nComp; c++ {
		k_reducedot_async(a.DevPtr(c), b.DevPtr(c), out, 0, a.Len(), reducecfg)
		total += sumPartials(out)
	}
	reduceBuffers <- out
	return total
}

// Maximum of absolute values of all elements.
func MaxAbs(in *data.Slice) float32 {
	util.Argument(in.NComp() == 1)
	out := reduceBuf(0)
	k_reducemaxabs_async(in.DevPtr(0), out, 0, in.Len(), maxReduceCfg(in.Len()))
	return copyback(out)
}

// Maximum of the norms of all vectors (x[i], y[i], z[i]).
//
//	max_i sqrt( x[i]*x[i] + y[i]*y[i] + z[i]*z[i] )
func MaxVecNorm(v *data.Slice) float64 {
	out := reduceBuf(0)
	k_reducemaxvecnorm2_async(v.DevPtr(0), v.DevPtr(1), v.DevPtr(2), out, 0, v.Len(), maxReduceCfg(v.Len()))
	return math.Sqrt(float64(copyback(out)))
}

// Maximum of the norms of the difference between all vectors (x1,y1,z1) and (x2,y2,z2)
//
//	(dx, dy, dz) = (x1, y1, z1) - (x2, y2, z2)
//	max_i sqrt( dx[i]*dx[i] + dy[i]*dy[i] + dz[i]*dz[i] )
func MaxVecDiff(x, y *data.Slice) float64 {
	util.Argument(x.Len() == y.Len())
	out := reduceBuf(0)
	k_reducemaxvecdiff2_async(x.DevPtr(0), x.DevPtr(1), x.DevPtr(2),
		y.DevPtr(0), y.DevPtr(1), y.DevPtr(2),
		out, 0, x.Len(), maxReduceCfg(x.Len()))
	return math.Sqrt(float64(copyback(out)))
}

var reduceBuffers chan unsafe.Pointer // pool of reduce GPU buffers

// reduceBufSize: one float per workgroup slot (the reduce kernels dispatch
// reducecfg.Grid.X groups, each writing its partial to dst[gl_WorkgroupID.x]).
// The max-style kernels only use slot 0 as their atomic-max accumulator, so
// the same oversized buffer serves both.
func reduceBufSize() int64 { return int64(reducecfg.Grid.X) * sizeofFloat32 }

// return a reduce GPU buffer from a pool, slot 0 initialized to initVal
// (used by the max-style kernels, which atomic-max into slot 0).
func reduceBuf(initVal float32) unsafe.Pointer {
	if reduceBuffers == nil {
		initReduceBuf()
	}
	buf := <-reduceBuffers
	// Queue the init on the GPU instead of a host->device copy: the host copy
	// would need an extra sync/flush before the reduction kernel every call.
	if err := vkPool.Fill(buf, 0, reduceBufSize()); err != nil {
		panic(err)
	}
	bits := math.Float32bits(initVal)
	if err := vkPool.Fill(buf, bits, sizeofFloat32); err != nil {
		panic(err)
	}
	return buf
}

// reducePartials returns a zeroed reduce buffer for the two-stage kernels
// (reducedot/reducesum), which write one partial sum per workgroup slot.
func reducePartials() unsafe.Pointer {
	if reduceBuffers == nil {
		initReduceBuf()
	}
	buf := <-reduceBuffers
	if err := vkPool.Fill(buf, 0, reduceBufSize()); err != nil {
		panic(err)
	}
	return buf
}

// sumPartials copies back the per-workgroup partial sums written by
// reducedot/reducesum and adds them up on the host. The caller recycles buf.
func sumPartials(buf unsafe.Pointer) float32 {
	n := int(reducecfg.Grid.X)
	partials := make([]float32, n)
	MemCpyDtoH(unsafe.Pointer(&partials[0]), buf, int64(n)*sizeofFloat32)
	var s float32
	for _, p := range partials {
		s += p
	}
	return s
}

// copy back single float result from GPU and recycle buffer
func copyback(buf unsafe.Pointer) float32 {
	var result float32
	MemCpyDtoH(unsafe.Pointer(&result), buf, sizeofFloat32)
	reduceBuffers <- buf
	return result
}

// initialize pool of reduce GPU buffers
func initReduceBuf() {
	const N = 128
	reduceBuffers = make(chan unsafe.Pointer, N)
	size := reduceBufSize()
	for i := 0; i < N; i++ {
		reduceBuffers <- MemAlloc(size)
	}
}

// launch configuration for reduce kernels (Sum/Dot keep the original 8-group
// layout and bit-compatible accumulation order).
var reducecfg = &config{Grid: Dim3{X: 8, Y: 1, Z: 1}, Block: Dim3{X: REDUCE_BLOCKSIZE, Y: 1, Z: 1}}

// maxReduceCfg picks a larger workgroup count for the order-independent
// max-style reductions. The original 8 groups come from CUDA's "8 SM" guess;
// on 40-CU integrated GPUs it leaves the GPU mostly idle while each thread
// grid-strides thousands of elements. Target ~16 elements/thread, bounded to
// [8, 512] groups so the final atomic-max combine stays cheap.
func maxReduceCfg(n int) *config {
	const elemsPerThread = 16
	const maxGroups = 512
	g := (n + REDUCE_BLOCKSIZE*elemsPerThread - 1) / (REDUCE_BLOCKSIZE * elemsPerThread)
	if g < 8 {
		g = 8
	}
	if g > maxGroups {
		g = maxGroups
	}
	return &config{Grid: Dim3{X: g, Y: 1, Z: 1}, Block: Dim3{X: REDUCE_BLOCKSIZE, Y: 1, Z: 1}}
}
