//go:build vulkan

// Vulkan backend: FFT plans (M2d), backed by VkFFT via vulkan/vkfft.go.
//
// Vulkan counterpart of fftplan.go + fft3dr2c.go + fft3dc2r.go, which carry
// //go:build !vulkan because they use cufft. The method sets mirror the CUDA
// versions exactly, so conv_demag.go / conv_mfm.go / hopfindex-solidangle-
// fourier.go compile unchanged.
//
// Layout (resolved from the VkFFT API guide + vkfft_shim.cpp):
//   - VkFFT axes are XYZ (size[0] = fastest = X); cuFFT is ZYX. Passing
//     sizes=[Nx,Ny,Nz] therefore transforms/halves X, matching cuFFT's
//     Plan3d(Nz,Ny,Nx) "xyz swap".
//   - R2C output is floor(Nx/2)+1 interleaved complex per (Y,Z) sequence,
//     which is exactly Nx+2 (even Nx) / Nx+1 (odd) reals — byte-for-byte the
//     cuFFT [2*(Nx/2+1), Ny, Nz] layout, so the spectrum copy is a flat copy.
//   - In-place R2C needs the input padded to an H(Y) stride of
//     Hs = 2*(floor(Nx/2)+1): X holds Nx reals, the Hs-Nx tail is ignored on
//     read. C2R is the reverse. ExecAsync pads/unpads ON THE GPU (vkpad /
//     vkunpad compute shaders) and moves the spectrum with vkCmdCopyBuffer,
//     so no data ever crosses the host bus: the old host-side path cost four
//     transfers + a CPU scatter per call (~20 ms for 1M cells on an APU,
//     where reading back device memory runs at ~400 MB/s), versus well under
//     a millisecond for the GPU-resident path.
//   - normalize=false matches cuFFT (unscaled forward + unscaled inverse);
//     mumax3 compensates with the 1/InputLen() factor in scaleRealParts.

package cuda

/*
#include <stdlib.h>
*/
import "C"

import (
	"unsafe"

	"github.com/mumax/3/data"
	"github.com/mumax/3/util"
	"github.com/mumax/3/vulkan"
)

func prod3(x, y, z int) int {
	return x * y * z
}

// hStride is the padded real-element count per (Y,Z) sequence for an R2C/C2R
// plan over an X axis of length Nx: 2*(floor(Nx/2)+1).
func hStride(Nx int) int {
	return 2 * (Nx/2 + 1)
}

// fftplan is the shared base for the R2C/C2R plans: a VkFFT plan running
// in place over a dedicated working buffer. The Device must outlive it.
type fftplan struct {
	dev  *vulkan.Device
	plan *vulkan.FFTPlan
	buf  *vulkan.Buffer
}

// Releases all resources associated with the FFT plan.
func (p *fftplan) Free() {
	if p == nil {
		return
	}
	if p.plan != nil {
		p.plan.Close()
		p.plan = nil
	}
	if p.buf != nil {
		p.buf.Free()
		p.buf = nil
	}
	p.dev = nil
}

// initFFTPlan creates the VkFFT R2C/C2R plan (performR2C=true) over a freshly
// allocated working buffer of exactly the size VkFFT requires.
func (p *fftplan) initFFTPlan(Nx, Ny, Nz int) {
	sizes := []int{Nx, Ny, Nz}
	nbytes, err := vulkan.FFTPlanSizeBytes(sizes, true)
	if err != nil {
		panic("cuda (vulkan): FFT plan size: " + err.Error())
	}
	dev, err := vulkan.DefaultDevice()
	if err != nil {
		panic("cuda (vulkan): " + err.Error())
	}
	buf, err := dev.Alloc(nbytes)
	if err != nil {
		panic("cuda (vulkan): FFT working buffer alloc: " + err.Error())
	}
	plan, err := dev.NewFFTPlan(sizes, true, false, buf)
	if err != nil {
		buf.Free()
		panic("cuda (vulkan): FFT plan create: " + err.Error())
	}
	p.dev = dev
	p.buf = buf
	p.plan = plan
}

// initFFTPlanOn builds a plan that always operates on the caller-provided
// buffer (the plan does not allocate or own storage). Used by the demag path
// so each component buffer has its own VkFFT plan and no descriptor switching
// happens between batched FFTs.
func (p *fftplan) initFFTPlanOn(Nx, Ny, Nz int, buf *vulkan.Buffer) {
	sizes := []int{Nx, Ny, Nz}
	dev, err := vulkan.DefaultDevice()
	if err != nil {
		panic("cuda (vulkan): " + err.Error())
	}
	plan, err := dev.NewFFTPlan(sizes, true, false, buf)
	if err != nil {
		panic("cuda (vulkan): FFT plan create: " + err.Error())
	}
	p.dev = dev
	p.plan = plan
	p.buf = nil
}

// RunInPlace records an in-place FFT on buf directly, without the extra
// packed->working->output copies used by ExecAsync. buf must already be in
// VkFFT's padded in-place layout and hold at least BufferFloats floats. Used
// by the demag hot path with pre-padded buffers.
func (p *fftplan) RunInPlace(buf *data.Slice, inverse bool) {
	if p == nil || p.plan == nil {
		panic("cuda (vulkan): FFT plan not initialised")
	}
	if buf == nil || uint64(buf.Len()) < p.plan.BufferFloats {
		panic("cuda (vulkan): RunInPlace: buffer too small")
	}
	nbytes := int64(buf.Len()) * sizeofFloat32
	b, err := vulkan.ActivePool().Bindable(buf.DevPtr(0), nbytes)
	if err != nil {
		panic("cuda (vulkan): RunInPlace bind: " + err.Error())
	}
	if err := p.plan.RunBuffer(b, inverse); err != nil {
		panic("cuda (vulkan): RunInPlace run: " + err.Error())
	}
}

// 3D single-precision real-to-complex FFT plan.
type fft3DR2CPlan struct {
	fftplan
	size [3]int
}

// 3D single-precision real-to-complex FFT plan.
func newFFT3DR2C(Nx, Ny, Nz int) fft3DR2CPlan {
	p := fft3DR2CPlan{size: [3]int{Nx, Ny, Nz}}
	p.initFFTPlan(Nx, Ny, Nz)
	return p
}

// newFFT3DR2COn creates a plan bound to an existing padded buffer (borrowed,
// not owned). The buffer must hold FFTPlanSizeBytes for this shape.
func newFFT3DR2COn(Nx, Ny, Nz int, buf *vulkan.Buffer) *fft3DR2CPlan {
	p := &fft3DR2CPlan{size: [3]int{Nx, Ny, Nz}}
	p.initFFTPlanOn(Nx, Ny, Nz, buf)
	return p
}

// Execute the R2C plan: real (packed, X-fastest) src -> complex spectrum dst.
//
// Fully GPU-resident: vkpad scatters src into the working buffer's padded
// layout, VkFFT runs in place, and vkCmdCopyBuffer moves the spectrum into
// dst. The final copy is asynchronous (queue-ordered after the FFT); host
// observers drain via Sync()/host copies as usual.
func (p *fft3DR2CPlan) ExecAsync(src, dst *data.Slice) {
	util.Argument(src.NComp() == 1 && dst.NComp() == 1)
	Nx, Ny, Nz := p.size[X], p.size[Y], p.size[Z]
	if src.Len() != p.InputLen() {
		panic("fft size mismatch: expecting src len " + itoa(p.InputLen()) + ", got " + itoa(src.Len()))
	}
	if dst.Len() != p.OutputLen() {
		panic("fft size mismatch: expecting dst len " + itoa(p.OutputLen()) + ", got " + itoa(dst.Len()))
	}
	Hs := hStride(Nx)
	N := prod3(Nx, Ny, Nz)
	pool := vulkan.ActivePool()

	// 1. GPU pad: src (packed) -> working buffer (Hs-padded, tail zeroed)
	srcBuf, err := pool.Bindable(src.DevPtr(0), int64(N)*4)
	if err != nil {
		panic("cuda (vulkan): fft bind src: " + err.Error())
	}
	prog := vkfftPadProgram(p.dev)
	bnd, err := prog.BindBuffers([]*vulkan.Buffer{srcBuf, p.buf})
	if err != nil {
		panic("cuda (vulkan): fft pad bind: " + err.Error())
	}
	if err := p.dev.DispatchGrid(prog, bnd, fftPadPush(Nx, Ny, Nz, Hs), 64, uint32(Hs*Ny*Nz)); err != nil {
		panic("cuda (vulkan): fft pad dispatch: " + err.Error())
	}
	bnd.Free() // ring descriptor set: no-op; buffers are caller-owned

	// 2. R2C forward, in place (the shim's fence wait also drains the pad
	// kernel: same queue, FIFO order)
	if err := p.plan.RunBuffer(p.buf, false); err != nil {
		panic("cuda (vulkan): fft R2C run: " + err.Error())
	}

	// 3. GPU copy: working buffer -> dst spectrum (layout == cuFFT, flat)
	outBytes := uint64(p.OutputLen()) * 4
	dstBuf, err := pool.Bindable(dst.DevPtr(0), int64(outBytes))
	if err != nil {
		panic("cuda (vulkan): fft bind dst: " + err.Error())
	}
	if err := p.dev.CopyBufferAsync(dstBuf, p.buf, outBytes); err != nil {
		panic("cuda (vulkan): fft spectrum copy: " + err.Error())
	}
}

// --- pad/unpad shader programs (cached per process) -------------------------

var (
	vkfftPadProg   *vulkan.Program
	vkfftUnpadProg *vulkan.Program
)

// vkfftPadProgram compiles (once) and returns the vkpad pipeline.
func vkfftPadProgram(dev *vulkan.Device) *vulkan.Program {
	if vkfftPadProg == nil {
		src, err := vulkan.ShaderSource("vkpad")
		if err != nil {
			panic("cuda (vulkan): shader vkpad: " + err.Error())
		}
		prog, err := dev.NewProgram(src, 2, 16)
		if err != nil {
			panic("cuda (vulkan): compile vkpad: " + err.Error())
		}
		vkfftPadProg = prog
	}
	return vkfftPadProg
}

// vkfftUnpadProgram compiles (once) and returns the vkunpad pipeline.
func vkfftUnpadProgram(dev *vulkan.Device) *vulkan.Program {
	if vkfftUnpadProg == nil {
		src, err := vulkan.ShaderSource("vkunpad")
		if err != nil {
			panic("cuda (vulkan): shader vkunpad: " + err.Error())
		}
		prog, err := dev.NewProgram(src, 2, 16)
		if err != nil {
			panic("cuda (vulkan): compile vkunpad: " + err.Error())
		}
		vkfftUnpadProg = prog
	}
	return vkfftUnpadProg
}

// fftPadPush packs the {Nx, Ny, Nz, Hs} int32 push block (little-endian).
func fftPadPush(Nx, Ny, Nz, Hs int) []byte {
	b := make([]byte, 16)
	for i, v := range [4]int{Nx, Ny, Nz, Hs} {
		b[i*4+0] = byte(v)
		b[i*4+1] = byte(v >> 8)
		b[i*4+2] = byte(v >> 16)
		b[i*4+3] = byte(v >> 24)
	}
	return b
}

// 3D size of the input array.
func (p *fft3DR2CPlan) InputSizeFloats() (Nx, Ny, Nz int) {
	return p.size[X], p.size[Y], p.size[Z]
}

// 3D size of the output array.
func (p *fft3DR2CPlan) OutputSizeFloats() (Nx, Ny, Nz int) {
	return 2 * (p.size[X]/2 + 1), p.size[Y], p.size[Z]
}

// Required length of the (1D) input array.
func (p *fft3DR2CPlan) InputLen() int {
	return prod3(p.InputSizeFloats())
}

// Required length of the (1D) output array.
func (p *fft3DR2CPlan) OutputLen() int {
	return prod3(p.OutputSizeFloats())
}

// 3D single-precision complex-to-real FFT plan (the inverse of R2C).
type fft3DC2RPlan struct {
	fftplan
	size [3]int
}

// 3D single-precision complex-to-real FFT plan.
func newFFT3DC2R(Nx, Ny, Nz int) fft3DC2RPlan {
	p := fft3DC2RPlan{size: [3]int{Nx, Ny, Nz}}
	p.initFFTPlan(Nx, Ny, Nz)
	return p
}

// Execute the C2R plan: complex spectrum src -> real (packed, X-fastest) dst.
//
// Fully GPU-resident (mirror of the R2C path): vkCmdCopyBuffer moves the
// spectrum into the working buffer, VkFFT runs the inverse in place, and
// vkunpad gathers the padded output into dst.
func (p *fft3DC2RPlan) ExecAsync(src, dst *data.Slice) {
	util.Argument(src.NComp() == 1 && dst.NComp() == 1)
	Nx, Ny, Nz := p.size[X], p.size[Y], p.size[Z]
	if src.Len() != p.InputLenFloats() {
		panic("fft size mismatch: expecting src len " + itoa(p.InputLenFloats()) + ", got " + itoa(src.Len()))
	}
	if dst.Len() != p.OutputLenFloats() {
		panic("fft size mismatch: expecting dst len " + itoa(p.OutputLenFloats()) + ", got " + itoa(dst.Len()))
	}
	Hs := hStride(Nx)
	N := prod3(Nx, Ny, Nz)
	pool := vulkan.ActivePool()

	// 1. GPU copy: src spectrum (cuFFT layout == VkFFT C2R input layout)
	//    -> working buffer
	inBytes := uint64(p.InputLenFloats()) * 4
	srcBuf, err := pool.Bindable(src.DevPtr(0), int64(inBytes))
	if err != nil {
		panic("cuda (vulkan): fft bind src: " + err.Error())
	}
	if err := p.dev.CopyBufferAsync(p.buf, srcBuf, inBytes); err != nil {
		panic("cuda (vulkan): fft spectrum copy: " + err.Error())
	}

	// 2. C2R inverse, in place (fence wait drains the copy: same queue)
	if err := p.plan.RunBuffer(p.buf, true); err != nil {
		panic("cuda (vulkan): fft C2R run: " + err.Error())
	}

	// 3. GPU unpad: working buffer (Hs-padded) -> dst (packed)
	dstBuf, err := pool.Bindable(dst.DevPtr(0), int64(N)*4)
	if err != nil {
		panic("cuda (vulkan): fft bind dst: " + err.Error())
	}
	prog := vkfftUnpadProgram(p.dev)
	bnd, err := prog.BindBuffers([]*vulkan.Buffer{p.buf, dstBuf})
	if err != nil {
		panic("cuda (vulkan): fft unpad bind: " + err.Error())
	}
	if err := p.dev.DispatchGrid(prog, bnd, fftPadPush(Nx, Ny, Nz, Hs), 64, uint32(N)); err != nil {
		panic("cuda (vulkan): fft unpad dispatch: " + err.Error())
	}
	bnd.Free()
}

// 3D size of the input array (the complex spectrum).
func (p *fft3DC2RPlan) InputSizeFloats() (Nx, Ny, Nz int) {
	return 2 * (p.size[X]/2 + 1), p.size[Y], p.size[Z]
}

// 3D size of the output array (the real data).
func (p *fft3DC2RPlan) OutputSizeFloats() (Nx, Ny, Nz int) {
	return p.size[X], p.size[Y], p.size[Z]
}

// Required length of the (1D) input array.
func (p *fft3DC2RPlan) InputLenFloats() int {
	return prod3(p.InputSizeFloats())
}

// Required length of the (1D) output array.
func (p *fft3DC2RPlan) OutputLenFloats() int {
	return prod3(p.OutputSizeFloats())
}

// bytesF32 reinterprets a little-endian float32 byte slice without copying.
func bytesF32(b []byte) []float32 {
	if len(b) == 0 {
		return nil
	}
	return unsafe.Slice((*float32)(unsafe.Pointer(&b[0])), len(b)/4)
}

// itoa is a tiny local int->string (avoids pulling strconv into the glue).
func itoa(v int) string {
	if v == 0 {
		return "0"
	}
	neg := v < 0
	if neg {
		v = -v
	}
	var b [20]byte
	i := len(b)
	for v > 0 {
		i--
		b[i] = byte('0' + v%10)
		v /= 10
	}
	if neg {
		i--
		b[i] = '-'
	}
	return string(b[i:])
}
