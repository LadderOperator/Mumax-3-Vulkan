//go:build vulkan

package cuda

// Focused check of the VkFFT R2C path against a naive CPU DFT, on a small
// NON-CUBE size (catches axis-order / stride bugs that a cube would hide).
//
// This isolates the FFT layout from the rest of the demag convolution: if the
// spectrum matches the CPU DFT here, ExecAsync's layout is right and any
// convolution error lives elsewhere (copypadmul2 scaling, kernel multiply, etc).

import (
	"math"
	"math/cmplx"
	"testing"

	"github.com/mumax/3/data"
)

const testPi = 3.141592653589793

func TestFFT3DR2CVsNaiveDFT(t *testing.T) {
	Init(0)

	const Nx, Ny, Nz = 4, 2, 2
	N := Nx * Ny * Nz
	idx := func(x, y, z int) int { return x + y*Nx + z*Nx*Ny } // x-fastest

	// deterministic input pattern
	in := make([]float32, N)
	for i := range in {
		in[i] = float32((i*7+3)%11) - 5
	}

	host := data.NewSlice(1, [3]int{Nx, Ny, Nz})
	h := host.Host() // [comp][flat]
	copy(h[0], in)

	src := NewSlice(1, [3]int{Nx, Ny, Nz})
	defer src.Free()
	data.Copy(src, host)

	plan := newFFT3DR2C(Nx, Ny, Nz)
	defer plan.Free()

	ox, oy, oz := plan.OutputSizeFloats()
	dst := NewSlice(1, [3]int{ox, oy, oz})
	defer dst.Free()

	plan.ExecAsync(src, dst)

	// spectrum, flat [Hs, Ny, Nz]: index = (2*kx+c) + Hs*ky + Hs*Ny*kz
	gs := dst.HostCopy().Host()[0]
	Hs := 2 * (Nx / 2 + 1)
	get := func(kx, ky, kz, c int) float32 {
		return gs[(2*kx+c) + Hs*ky + Hs*Ny*kz]
	}

	maxErr := float32(0)
	for kz := 0; kz < Nz; kz++ {
		for ky := 0; ky < Ny; ky++ {
			for kx := 0; kx <= Nx/2; kx++ {
				var s complex128 = 0
				for z := 0; z < Nz; z++ {
					for y := 0; y < Ny; y++ {
						for x := 0; x < Nx; x++ {
							v := complex(float64(in[idx(x, y, z)]), 0)
							phase := -2 * testPi * (float64(kx*x)/float64(Nx) +
								float64(ky*y)/float64(Ny) + float64(kz*z)/float64(Nz))
							s += v * cmplx.Rect(1, phase) // e^{i*phase} = cos + i sin
						}
					}
				}
				if dre := absF32(get(kx, ky, kz, 0), float32(real(s))); dre > maxErr {
					maxErr = dre
				}
				if dim := absF32(get(kx, ky, kz, 1), float32(imag(s))); dim > maxErr {
					maxErr = dim
				}
			}
		}
	}

	t.Logf("R2C %dx%dx%d vs naive DFT: max|GPU-CPU| = %.3e (|S|max~%d)", Nx, Ny, Nz, maxErr, N)
	if maxErr > 1e-3*float32(N) {
		t.Fatalf("R2C spectrum mismatch vs naive DFT: maxErr=%.3e (N=%d)", maxErr, N)
	}
}

func absF32(a, b float32) float32 {
	if a > b {
		return a - b
	}
	return b - a
}
// Round-trip: R2C then C2R must reproduce the input up to a constant scale
// (normalize=false leaves the unscaled 1/N compensation to the caller, exactly
// like cuFFT). This validates the C2R direction's layout: spectrum input +
// real-output gather.
func TestFFT3DRoundTrip(t *testing.T) {
	Init(0)
	const Nx, Ny, Nz = 8, 4, 2
	N := Nx * Ny * Nz

	in := make([]float32, N)
	for i := range in {
		in[i] = float32((i*7+3)%11) - 5
	}

	host := data.NewSlice(1, [3]int{Nx, Ny, Nz})
	copy(host.Host()[0], in)

	src := NewSlice(1, [3]int{Nx, Ny, Nz})
	defer src.Free()
	data.Copy(src, host)

	r2c := newFFT3DR2C(Nx, Ny, Nz)
	defer r2c.Free()
	c2r := newFFT3DC2R(Nx, Ny, Nz)
	defer c2r.Free()

	ox, oy, oz := r2c.OutputSizeFloats()
	spec := NewSlice(1, [3]int{ox, oy, oz})
	defer spec.Free()
	r2c.ExecAsync(src, spec)

	back := NewSlice(1, [3]int{Nx, Ny, Nz})
	defer back.Free()
	c2r.ExecAsync(spec, back)

	got := back.HostCopy().Host()[0]
	// out should equal c * in for a single constant c; estimate c from a
	// non-zero element and verify all of them.
	var c float64
	for i := range in {
		if in[i] != 0 {
			c = float64(got[i]) / float64(in[i])
			break
		}
	}
	maxDev := float64(0)
	for i := range in {
		dev := absF64(float64(got[i]), c*float64(in[i]))
		if dev > maxDev {
			maxDev = dev
		}
	}
	t.Logf("round-trip %dx%dx%d: scale c=%.6f (N=%d), max|out - c*in| = %.3e",
		Nx, Ny, Nz, c, N, maxDev)
	if maxDev > 1e-3*math.Abs(c)*float64(N) {
		t.Fatalf("round-trip mismatch: scale=%.6f maxDev=%.3e", c, maxDev)
	}
}

func absF64(a, b float64) float64 {
	if a > b {
		return a - b
	}
	return b - a
}
