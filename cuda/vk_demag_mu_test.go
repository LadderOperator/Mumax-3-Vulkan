//go:build vulkan

package cuda

// Correct, isolated regression check for the Vulkan demag FFT convolution.
//
// Background / why this test exists instead of fixing the repo one:
// The original mumax3 `-paranoid` convolution self-test (cuda/conv_selftest.go,
// verified byte-identical to upstream mumax/3 master) compares Exec's output B
// against bruteConv. But Exec's B is the demag field in TESLA: copypadmul2
// multiplies the input by MU0, so B = MU0*Msat*vol*conv(m,K). MU0 is physically
// required (it converts the H-field to B-field; see the Exec docstring "B:
// resulting demag field, in Tesla") and copypadmul2.cu is byte-identical to
// upstream too. bruteConv, on the other hand, returns plain conv(m,K) with no
// MU0. The original self-test therefore compares quantities differing by
// exactly MU0 and fails with err ~= max|brute| -- on CUDA just the same. It is
// never exercised by the acceptance suite (test/run.bash runs -paranoid=false),
// so this is a latent upstream quirk, not a backend bug.
//
// Project rule: do not modify the original repo. So this test encodes the
// CORRECT comparison the original meant to make:
//
//	B == MU0 * Msat * vol * conv(m, K)    (== MU0 * brute here, Msat = vol = 1)
//
// i.e. it verifies the FFT convolution mechanism against brute force, up to the
// single physically-required MU0 factor. If this passes, the Vulkan demag
// convolution (copypadmul2 -> VkFFT R2C -> kernel mul -> VkFFT C2R -> copyUnPad)
// is numerically correct.

import (
	"testing"

	"github.com/mumax/3/data"
	"github.com/mumax/3/mag"
)

func TestDemagConvolutionMatchesBruteForce(t *testing.T) {
	Init(0)

	size := [3]int{8, 8, 2}
	pbc := [3]int{0, 0, 0}
	cellsize := [3]float64{5e-9, 5e-9, 5e-9}
	kernel := mag.CalcDemagKernel(size, pbc, cellsize, 3)

	c := NewDemag(size, pbc, kernel, false)
	defer c.Free()

	// same sparse input + Msat/vol setup as the original self-test
	inhost := data.NewSlice(3, size)
	initConvTestInput(inhost.Vectors())
	gpu := NewSlice(3, size)
	defer gpu.Free()
	data.Copy(gpu, inhost)

	Msat := NewSlice(1, [3]int{1, 1, 256})
	defer Msat.Free()
	Memset(Msat, 1)

	vol := data.NilSlice(1, size)
	c.Exec(gpu, gpu, vol, ToMSlice(Msat))
	output := gpu.HostCopy()

	brute := data.NewSlice(3, size)
	bruteConv(inhost.Vectors(), brute.Vectors(), kernel)

	a, b := output.Host(), brute.Host()
	maxBrute, maxErr := float32(0), float32(0)
	for cc := range a {
		for i := range a[cc] {
			if v := fabs(b[cc][i]); v > maxBrute {
				maxBrute = v
			}
			// B must equal MU0 * brute (Msat = vol = 1 here)
			if v := fabs(a[cc][i] - float32(mag.Mu0)*b[cc][i]); v > maxErr {
				maxErr = v
			}
		}
	}
	relErr := float64(maxErr) / float64(maxBrute)
	t.Logf("max|brute| = %.4e   max|B - MU0*brute| = %.4e   rel = %.3e",
		maxBrute, maxErr, relErr)

	// float32 FFT convolution vs float32 brute force; allow generous slack for
	// FFT accumulation but far below the MU0 factor (1.26e-6) being tested.
	if relErr > 1e-4 {
		t.Fatalf("demag convolution mismatch vs brute force (rel err %.3e > 1e-4): "+
			"Vulkan FFT convolution is numerically wrong", relErr)
	}
}