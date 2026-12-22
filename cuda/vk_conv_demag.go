//go:build vulkan

// Vulkan backend: demag convolution.
// Vulkan counterpart of conv_demag.go: identical logic, but uses one padded
// in-place VkFFT buffer per component and fused pad/unpad shaders, eliminating
// the generic fft3DR2C/C2R pad+copy+unpad round-trips.

package cuda

import (
	"runtime"
	"runtime/debug"
	"unsafe"

	"github.com/mumax/3/data"
	"github.com/mumax/3/util"
	"github.com/mumax/3/vulkan"
)

// Stores the necessary state to perform FFT-accelerated convolution
// with magnetostatic kernel (or other kernel of same symmetry).
type DemagConvolution struct {
	inputSize        [3]int            // 3D size of the input/output data
	realKernSize     [3]int            // Size of kernel and logical FFT size.
	fftKernLogicSize [3]int            // logic size FFTed kernel, real parts only, we store less
	fftRBuf          [3]*data.Slice    // FFT input buf; 2D: Z shares storage with X.
	fftCBuf          [3]*data.Slice    // FFT output buf; 2D: Z shares storage with X.
	kern             [3][3]*data.Slice // FFT kernel on device
	plans            [3]*fft3DR2CPlan  // one in-place plan per padded component buffer (2D: Z shares X)
}

// Initializes a convolution to evaluate the demag field for the given mesh geometry.
// Sanity-checked if test == true (slow-ish for large meshes).
func NewDemag(inputSize, PBC [3]int, kernel [3][3]*data.Slice, test bool) *DemagConvolution {
	c := new(DemagConvolution)
	c.inputSize = inputSize
	c.realKernSize = kernel[X][X].Size()
	load := func(i, j int) *data.Slice { return kernel[i][j] }
	c.init(load, !test)
	// The host kernel slices were uploaded (and, in normal runs, disabled)
	// by init; kCmplx and fftKern are gone now too. Reclaim this transient
	// host memory before the time-integration loop starts.
	runtime.GC()
	debug.FreeOSMemory()
	if test {
		testConvolution(c, PBC, kernel)
		for i := 0; i < 3; i++ {
			for j := i; j < 3; j++ {
				if kernel[i][j] != nil {
					kernel[i][j].Disable()
				}
			}
		}
		runtime.GC()
		debug.FreeOSMemory()
	}
	return c
}

// NewDemagLazy is like NewDemag but loads each demag-kernel component on
// demand via load(i,j). The loader may return a freshly allocated host slice,
// which init releases as soon as it has been uploaded, so only one kernel
// component is resident in host memory at a time (important for large 2D/3D
// grids on unified-memory iGPUs).
func NewDemagLazy(inputSize, PBC [3]int, realKernSize [3]int, load func(i, j int) *data.Slice) *DemagConvolution {
	c := new(DemagConvolution)
	c.inputSize = inputSize
	c.realKernSize = realKernSize
	c.init(load, true)
	runtime.GC()
	debug.FreeOSMemory()
	return c
}

// Calculate the demag field of m * vol * Msat, store result in B.
//
//	m:    magnetization normalized to unit length
//	vol:  unitless mask used to scale m's length, may be nil
//	Msat: saturation magnetization in A/m
//	B:    resulting demag field, in Tesla
func (c *DemagConvolution) Exec(B, m, vol *data.Slice, Msat MSlice) {
	util.Argument(B.Size() == c.inputSize && m.Size() == c.inputSize)
	if c.is2D() {
		c.exec2D(B, m, vol, Msat)
	} else {
		c.exec3D(B, m, vol, Msat)
	}
}

func (c *DemagConvolution) exec3D(outp, inp, vol *data.Slice, Msat MSlice) {
	for i := 0; i < 3; i++ { // FW FFT
		c.fwFFT(i, inp, vol, Msat)
	}

	// kern mul
	kernMulRSymm3D_async(c.fftCBuf,
		c.kern[X][X], c.kern[Y][Y], c.kern[Z][Z],
		c.kern[Y][Z], c.kern[X][Z], c.kern[X][Y],
		c.fftKernLogicSize[X], c.fftKernLogicSize[Y], c.fftKernLogicSize[Z])

	for i := 0; i < 3; i++ { // BW FFT
		c.bwFFT(i, outp)
	}
}

func (c *DemagConvolution) exec2D(outp, inp, vol *data.Slice, Msat MSlice) {
	// Convolution is separated into
	// a 1D convolution for z and a 2D convolution for xy.
	// So only 2 FFT buffers are needed at the same time.
	Nx, Ny := c.fftKernLogicSize[X], c.fftKernLogicSize[Y]

	// Z
	c.fwFFT(Z, inp, vol, Msat)
	kernMulRSymm2Dz_async(c.fftCBuf[Z], c.kern[Z][Z], Nx, Ny)
	c.bwFFT(Z, outp)

	// XY
	c.fwFFT(X, inp, vol, Msat)
	c.fwFFT(Y, inp, vol, Msat)
	kernMulRSymm2Dxy_async(c.fftCBuf[X], c.fftCBuf[Y],
		c.kern[X][X], c.kern[Y][Y], c.kern[X][Y], Nx, Ny)
	c.bwFFT(X, outp)
	c.bwFFT(Y, outp)
}

func (c *DemagConvolution) is2D() bool {
	return c.inputSize[Z] == 1
}

// forward FFT component i: zero-pad+scale directly into the padded VkFFT
// buffer, then run R2C in place there (no separate pad/copy buffers).
func (c *DemagConvolution) fwFFT(i int, inp, vol *data.Slice, Msat MSlice) {
	in := inp.Comp(i)
	vkPadMulPadded(c.fftRBuf[i], in, vol, Msat, c.fftRBuf[i].Size(), c.inputSize)
	c.plans[i].RunInPlace(c.fftRBuf[i], false)
}

// backward FFT component i: run C2R in place on the spectrum buffer, then
// extract the input box directly out of the padded output.
func (c *DemagConvolution) bwFFT(i int, outp *data.Slice) {
	c.plans[i].RunInPlace(c.fftCBuf[i], true)
	out := outp.Comp(i)
	vkUnpadOut(out, c.fftCBuf[i], c.inputSize, c.fftCBuf[i].Size())
}

func (c *DemagConvolution) init(load func(i, j int) *data.Slice, releaseHost bool) {
	// One padded buffer per component serves as VkFFT input, spectrum and
	// inverse output (VkFFT runs in place). 2D reuses X for Z.
	nc := fftR2COutputSizeFloats(c.realKernSize)
	c.fftRBuf[X] = NewSlice(1, nc)
	c.fftRBuf[Y] = NewSlice(1, nc)
	c.fftCBuf[X] = c.fftRBuf[X]
	c.fftCBuf[Y] = c.fftRBuf[Y]
	if c.is2D() {
		c.fftRBuf[Z] = c.fftRBuf[X]
		c.fftCBuf[Z] = c.fftRBuf[X]
	} else {
		c.fftRBuf[Z] = NewSlice(1, nc)
		c.fftCBuf[Z] = c.fftRBuf[Z]
	}

	// init FFT plans, one bound to each padded component buffer
	bindBuf := func(s *data.Slice) *vulkan.Buffer {
		nbytes := int64(s.Len()) * sizeofFloat32
		b, err := vkPool.Bindable(s.DevPtr(0), nbytes)
		if err != nil {
			panic("cuda (vulkan): demag plan bind: " + err.Error())
		}
		return b
	}
	c.plans[X] = newFFT3DR2COn(c.realKernSize[X], c.realKernSize[Y], c.realKernSize[Z], bindBuf(c.fftRBuf[X]))
	c.plans[Y] = newFFT3DR2COn(c.realKernSize[X], c.realKernSize[Y], c.realKernSize[Z], bindBuf(c.fftRBuf[Y]))
	if c.is2D() {
		c.plans[Z] = c.plans[X]
	} else {
		c.plans[Z] = newFFT3DR2COn(c.realKernSize[X], c.realKernSize[Y], c.realKernSize[Z], bindBuf(c.fftRBuf[Z]))
	}

	// logic size of FFT(kernel): store real parts only
	c.fftKernLogicSize = fftR2COutputSizeFloats(c.realKernSize)
	util.Assert(c.fftKernLogicSize[X]%2 == 0)
	c.fftKernLogicSize[X] /= 2

	// physical size of FFT(kernel): store only non-redundant part exploiting Y, Z mirror symmetry
	// X mirror symmetry already exploited: FFT(kernel) is purely real.
	physKSize := [3]int{c.fftKernLogicSize[X], c.fftKernLogicSize[Y]/2 + 1, c.fftKernLogicSize[Z]/2 + 1}

	output := c.fftRBuf[0]
	packed := NewSlice(1, c.realKernSize)
	defer packed.Free()
	fftKern := data.NewSlice(1, physKSize)
	kCSize := physKSize
	kCSize[X] *= 2                     // size of kernel after removing Y,Z redundant parts, but still complex
	kCmplx := data.NewSlice(1, kCSize) // not yet exploiting X symmetry
	kc := kCmplx.Scalars()
	outSize := output.Size()

	for i := 0; i < 3; i++ {
		for j := i; j < 3; j++ { // upper triangular part
			if c.is2D() && ((i == X && j == Z) || (i == Y && j == Z)) {
				continue // element not needed in 2D
			}
			realKern := load(i, j)
			if realKern != nil { // ignore 0's
				data.Copy(packed, realKern)
				if releaseHost {
					// realKern is a host-side cached kernel (up to 1 GiB per
					// component at 8192^2). It has been uploaded; drop its CPU
					// backing now so GC can reclaim it before the next component.
					realKern.Disable()
				}
				vkPadPacked(output, packed, c.realKernSize[X], c.realKernSize[Y], c.realKernSize[Z], nc[X])
				c.plans[X].RunInPlace(output, false)

				// Copy only the non-redundant part straight from the padded
				// GPU output into kCmplx (rows are contiguous with Hs stride).
				rowFloats := kCSize[Y] * kCSize[X]
				rowBytes := int64(rowFloats) * sizeofFloat32
				planeFloats := outSize[X] * outSize[Y]
				for iz := 0; iz < kCSize[Z]; iz++ {
					srcOff := iz * planeFloats * sizeofFloat32
					src := unsafe.Pointer(uintptr(output.DevPtr(0)) + uintptr(srcOff))
					dst := unsafe.Pointer(&kc[iz][0][0])
					MemCpyDtoH(dst, src, rowBytes)
				}

				// extract real parts (X symmetry)
				scaleRealParts(fftKern, kCmplx, 1/float32(c.plans[X].InputLen()))
				c.kern[i][j] = GPUCopy(fftKern)
				if releaseHost {
					runtime.GC() // reclaim the just-released cached kernel slice
				}
			}
		}
	}
}

func (c *DemagConvolution) Free() {
	if c == nil {
		return
	}
	// Destroy plans first: their VkFFT state borrows the buffer handles.
	for i := 0; i < 3; i++ {
		p := c.plans[i]
		if p == nil {
			continue
		}
		p.Free()
		for j := i + 1; j < 3; j++ {
			if c.plans[j] == p {
				c.plans[j] = nil
			}
		}
		c.plans[i] = nil
	}
	c.inputSize = [3]int{}
	c.realKernSize = [3]int{}
	for i := 0; i < 3; i++ {
		c.fftCBuf[i].Free()
		c.fftRBuf[i].Free()
		c.fftCBuf[i] = nil
		c.fftRBuf[i] = nil

		for j := 0; j < 3; j++ {
			c.kern[i][j].Free()
			c.kern[i][j] = nil
		}
		cudaCtx.SetCurrent()
	}
}
