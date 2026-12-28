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
	// The 32x32 film needs multiple workgroups along the row-batch
	// dimension on the RX 550. A single batch misses the regression.
	for _, size := range [][3]int{{8, 8, 2}, {32, 32, 1}, {64, 48, 1}} {
		checkDemagConvolution(t, size)
	}
}

func checkDemagConvolution(t *testing.T, size [3]int) {
	t.Helper()
	pbc := [3]int{0, 0, 0}
	cellsize := [3]float64{5e-9, 5e-9, 5e-9}
	kernel := mag.CalcDemagKernel(size, pbc, cellsize, 3)

	// NewDemag releases the host kernel after uploading it.
	inhost := data.NewSlice(3, size)
	initConvTestInput(inhost.Vectors())
	brute := data.NewSlice(3, size)
	bruteConv(inhost.Vectors(), brute.Vectors(), kernel)
	c := NewDemag(size, pbc, kernel, false)
	defer c.Free()

	gpu := NewSlice(3, size)
	defer gpu.Free()
	data.Copy(gpu, inhost)

	Msat := NewSlice(1, size)
	defer Msat.Free()
	Memset(Msat, 1)

	vol := data.NilSlice(1, size)
	c.Exec(gpu, gpu, vol, ToMSlice(Msat))
	output := gpu.HostCopy()

	a, b := output.Host(), brute.Host()
	maxBrute, maxErr := float32(0), float32(0)
	for cc := range a {
		for i := range a[cc] {
			if v := fabs(b[cc][i]); v > maxBrute {
				maxBrute = v
			}
			// B must equal MU0 * brute (Msat = vol = 1 here)
			if v := fabs(a[cc][i] - float32(mag.Mu0)*b[cc][i]); v != v {
				t.Fatalf("NaN at size %v component %d cell %d", size, cc, i)
			} else if v > maxErr {
				maxErr = v
			}
		}
	}
	relErr := float64(maxErr) / (mag.Mu0 * float64(maxBrute))
	t.Logf("size=%v max|brute| = %.4e   max|B - MU0*brute| = %.4e   rel = %.3e",
		size, maxBrute, maxErr, relErr)

	// float32 FFT convolution vs float32 brute force; allow generous slack for
	// FFT accumulation relative to the peak reference field in tesla.
	if relErr > 1e-4 {
		t.Fatalf("demag convolution mismatch vs brute force (rel err %.3e > 1e-4): "+
			"Vulkan FFT convolution is numerically wrong", relErr)
	}
}
