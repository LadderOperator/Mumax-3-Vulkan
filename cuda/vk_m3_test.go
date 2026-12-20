//go:build vulkan

// M3 acceptance tests: the cu/curand Vulkan shims as the engine uses them.
//
// Mirrors engine/temperature.go (curand.CreateGenerator + SetSeed +
// GenerateNormal), engine/gui.go (cu.MemGetInfo) and cmd/mumax3/queue.go
// (cu.DeviceGetCount).

package cuda

import (
	"math"
	"testing"

	"github.com/mumax/3/cuda/cu"
	"github.com/mumax/3/cuda/curand"
)

func TestCuShimVulkan(t *testing.T) {
	Init(0)

	free, total := cu.MemGetInfo()
	t.Logf("MemGetInfo: free=%dMB total=%dMB", free>>20, total>>20)
	if total <= 0 {
		t.Fatalf("MemGetInfo total = %d, want > 0", total)
	}
	if free <= 0 || free > total {
		t.Errorf("MemGetInfo free = %d, want 0 < free <= total(%d)", free, total)
	}

	n := cu.DeviceGetCount()
	t.Logf("DeviceGetCount = %d", n)
	if n < 1 {
		t.Fatalf("DeviceGetCount = %d, want >= 1", n)
	}

	if cu.SIZEOF_FLOAT32 != 4 || cu.SIZEOF_FLOAT != 4 || cu.SIZEOF_FLOAT64 != 8 {
		t.Errorf("unexpected size constants: %d %d %d",
			cu.SIZEOF_FLOAT32, cu.SIZEOF_FLOAT, cu.SIZEOF_FLOAT64)
	}
	cu.Init(0) // no-op, must not panic
}

func TestCurandVulkan(t *testing.T) {
	Init(0)

	const N = 1 << 20
	const mean = 0.0
	const stddev = 1.0
	const seed = int64(20261220)

	// engine/temperature.go path: create, seed, generate into a GPU slice
	noise := NewSlice(1, [3]int{N, 1, 1})
	defer noise.Free()

	g := curand.CreateGenerator(curand.PSEUDO_DEFAULT)
	g.SetSeed(seed)
	g.GenerateNormal(uintptr(noise.DevPtr(0)), N, mean, stddev)

	got := noise.HostCopy().Scalars()[0][0]

	var sum float64
	for _, v := range got {
		sum += float64(v)
	}
	gotMean := sum / N
	seMean := stddev / math.Sqrt(N)
	if math.Abs(gotMean-mean) > 5*seMean {
		t.Errorf("mean %v too far from %v (se=%v)", gotMean, mean, seMean)
	}

	var varsum float64
	for _, v := range got {
		dv := float64(v) - gotMean
		varsum += dv * dv
	}
	gotStd := math.Sqrt(varsum / (N - 1))
	if math.Abs(gotStd-stddev) > 0.02*stddev {
		t.Errorf("stddev %v too far from %v", gotStd, stddev)
	}
	t.Logf("curand vulkan: N=%d mean=%.4f stddev=%.4f", N, gotMean, gotStd)

	// determinism: a fresh generator with the same seed => identical bytes
	noise2 := NewSlice(1, [3]int{N, 1, 1})
	defer noise2.Free()
	g2 := curand.CreateGenerator(curand.PSEUDO_DEFAULT)
	g2.SetSeed(seed)
	g2.GenerateNormal(uintptr(noise2.DevPtr(0)), N, mean, stddev)

	a := noise.HostCopy().Scalars()[0][0]
	b := noise2.HostCopy().Scalars()[0][0]
	for i := range a {
		if math.Float32bits(a[i]) != math.Float32bits(b[i]) {
			t.Fatalf("same seed: bit mismatch at %d (%v != %v)", i, a[i], b[i])
		}
	}

	// guard: zero-length generation must not panic
	g.GenerateNormal(uintptr(noise.DevPtr(0)), 0, mean, stddev)
}
