//go:build vulkan

// Vulkan-only fused pad/unpad helpers for the demag convolution.
//
// The generic fft3DR2CPlan.ExecAsync path copies packed -> VkFFT working
// buffer -> padded spectrum, and C2R copies spectrum -> working buffer ->
// packed -> cropped output. In the demag hot loop that is ~2.7 GB/step of
// avoidable traffic at 2048^2. These helpers let the demag path feed VkFFT
// directly in its padded in-place layout and consume the padded output
// directly, eliminating the intermediate buffers and copies.

package cuda

import (
	"math"
	"unsafe"

	"github.com/mumax/3/data"
	"github.com/mumax/3/util"
)

// vkPadPacked scatters a packed real array [Nx,Ny,Nz] into the VkFFT padded
// layout [Hs,Ny,Nz], zeroing the Hs-Nx tail. Uses the existing vkpad shader.
func vkPadPacked(dst, src *data.Slice, nx, ny, nz, hs int) {
	prog := vkfftPadProgram(vkDev)
	pb := newPush(16)
	pb.i32(int32(nx))
	pb.i32(int32(ny))
	pb.i32(int32(nz))
	pb.i32(int32(hs))
	total := hs * ny * nz
	vkRun(prog, []unsafe.Pointer{src.DevPtr(0), dst.DevPtr(0)}, pb.b, 64, total)
}

// vkPadMulPadded zero-pads + scales (Bsat*vol) the magnetization directly
// into the H(X)-padded VkFFT buffer in one dispatch.
func vkPadMulPadded(dst, src, vol *data.Slice, Msat MSlice, dstShape, srcShape [3]int) {
	util.Argument(dst.Len() == dstShape[X]*dstShape[Y]*dstShape[Z])
	util.Argument(src.Len() == srcShape[X]*srcShape[Y]*srcShape[Z])

	prog := vkLoad("vkpadmul", 4, 36, 64)
	pb := newPush(36)
	pb.i32(int32(dstShape[X])) // Hs (padded row stride)
	pb.i32(int32(dstShape[Y])) // Dy
	pb.i32(int32(dstShape[Z])) // Dz
	pb.i32(int32(srcShape[X]))
	pb.i32(int32(srcShape[Y]))
	pb.i32(int32(srcShape[Z]))
	msMul := Msat.Mul(0)
	msTok := Msat.DevPtr(0)
	msNull := uint32(0)
	if msTok == nil {
		msNull = 1
		msTok = dst.DevPtr(0)
	}
	pb.f32(msMul)
	pb.f32(float32(4 * math.Pi * 1e-7))
	pb.u32(msNull)

	volTok := unsafe.Pointer(nil)
	if vol != nil {
		volTok = vol.DevPtr(0)
	}
	if volTok == nil {
		volTok = vkOnesBuf(srcShape[X] * srcShape[Y] * srcShape[Z])
	}
	total := dstShape[X] * dstShape[Y] * dstShape[Z]
	vkRun(prog, []unsafe.Pointer{dst.DevPtr(0), src.DevPtr(0), msTok, volTok}, pb.b, 64, total)
}

// vkUnpadOut extracts the real-space output box from the padded VkFFT buffer.
func vkUnpadOut(dst, src *data.Slice, dstShape, paddedShape [3]int) {
	prog := vkLoad("vkunpadout", 2, 20, 64)
	pb := newPush(20)
	pb.i32(int32(paddedShape[X])) // Hs (padded row stride)
	pb.i32(int32(paddedShape[Y])) // Dy
	pb.i32(int32(dstShape[X]))
	pb.i32(int32(dstShape[Y]))
	pb.i32(int32(dstShape[Z]))
	total := dstShape[X] * dstShape[Y] * dstShape[Z]
	vkRun(prog, []unsafe.Pointer{dst.DevPtr(0), src.DevPtr(0)}, pb.b, 64, total)
}
