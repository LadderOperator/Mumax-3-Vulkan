//go:build vulkan

// End-to-end check of the Vulkan glue path for one kernel:
// cuda.Init -> data.Slice -> k_madd2_async -> vulkan.Dispatch -> compare.
//
// The data and the tolerance mirror vulkan-verify/verify_madd2.c (the C-side
// L1 harness): xorshift32 input with seed 20240612, fac1=2.5, fac2=-1.25,
// |GPU-CPU| <= 1e-6 element-wise.

package cuda

import (
	"math"
	"testing"

	"github.com/mumax/3/data"
)

// xorshift32, identical to the C harness.
type xorshift32 struct{ state uint32 }

func (r *xorshift32) next() float32 {
	r.state ^= r.state << 13
	r.state ^= r.state >> 17
	r.state ^= r.state << 5
	return float32(int32(r.state&0xFFFFFF))/16777216.0 - 0.5
}

func TestMadd2GlueVulkan(t *testing.T) {
	Init(0)

	const N = 1 << 20
	const fac1 = 2.5
	const fac2 = -1.25

	// host input + CPU reference (float32 arithmetic, like the C harness)
	src1 := data.NewSlice(1, [3]int{N, 1, 1})
	src2 := data.NewSlice(1, [3]int{N, 1, 1})
	s1, s2 := src1.Scalars()[0][0], src2.Scalars()[0][0] // [x] for size [N,1,1]
	ref := make([]float32, N)
	rng := &xorshift32{state: 20240612}
	for i := 0; i < N; i++ {
		s1[i] = rng.next()
		s2[i] = rng.next()
		ref[i] = fac1*s1[i] + fac2*s2[i]
	}

	// GPU side
	gpu1 := GPUCopy(src1)
	gpu2 := GPUCopy(src2)
	dst := NewSlice(1, [3]int{N, 1, 1})

	k_madd2_async(dst.DevPtr(0), gpu1.DevPtr(0), fac1, gpu2.DevPtr(0), fac2, N, make1DConf(N))

	got := dst.HostCopy().Scalars()[0][0]
	maxerr := 0.0
	bad := 0
	for i := 0; i < N; i++ {
		e := math.Abs(float64(got[i]) - float64(ref[i]))
		if e > maxerr {
			maxerr = e
		}
		if e > 1e-6 {
			bad++
		}
	}
	t.Logf("madd2 glue: N=%d max|GPU-CPU|=%.3e mismatched=%d", N, maxerr, bad)
	if bad != 0 {
		t.Fatalf("madd2: %d elements exceed 1e-6", bad)
	}
}
