package vulkan

// RNG tests (M3): determinism, statistical correctness, device counting.
//
// Note on the comparison criterion: the shader's Box-Muller uses GPU
// transcendentals (log/cos/sin), which differ from Go's math package by a
// few ulps (progress report §5.19). So the check is statistical, plus
// bit-identical reproducibility for the same seed (GPU-vs-GPU).

import (
	"math"
	"testing"
	"unsafe"
)

func setupPool(t *testing.T) (*Device, *MemPool) {
	t.Helper()
	d, err := DefaultDevice()
	if err != nil {
		t.Skipf("no Vulkan device: %v", err)
	}
	policy := d.DetectPolicy()
	_ = policy
	pool, err := NewMemPool(d, 64<<20, nil)
	if err != nil {
		t.Fatalf("NewMemPool: %v", err)
	}
	return d, pool
}

func TestRngNormalDeterminism(t *testing.T) {
	d, pool := setupPool(t)
	defer pool.Close()

	const N = 1 << 16
	const seed = 12345

	tok1, err := pool.Alloc(int64(N) * 4)
	if err != nil {
		t.Fatal(err)
	}
	tok2, err := pool.Alloc(int64(N) * 4)
	if err != nil {
		t.Fatal(err)
	}

	if err := GenerateNormal(pool, tok1, N, 0, 1, seed); err != nil {
		t.Fatal(err)
	}
	if err := GenerateNormal(pool, tok2, N, 0, 1, seed); err != nil {
		t.Fatal(err)
	}

	// GenerateNormal dispatches asynchronously; drain the queue before the
	// raw pool read (pool.DtoH itself does not sync).
	d.Sync()
	out1 := make([]byte, N*4)
	out2 := make([]byte, N*4)
	if err := pool.DtoH(out1, tok1); err != nil {
		t.Fatal(err)
	}
	if err := pool.DtoH(out2, tok2); err != nil {
		t.Fatal(err)
	}
	for i := range out1 {
		if out1[i] != out2[i] {
			t.Fatalf("same seed produced different bytes at %d", i)
		}
	}
}

func TestRngNormalStatistics(t *testing.T) {
	d, pool := setupPool(t)
	defer pool.Close()

	const N = 1 << 20
	const mean = 0.0
	const stddev = 2.0

	tok, err := pool.Alloc(int64(N) * 4)
	if err != nil {
		t.Fatal(err)
	}
	if err := GenerateNormal(pool, tok, N, mean, stddev, 42); err != nil {
		t.Fatal(err)
	}
	d.Sync() // drain the async RNG dispatch before reading back
	buf := make([]byte, N*4)
	if err := pool.DtoH(buf, tok); err != nil {
		t.Fatal(err)
	}
	vals := unsafe.Slice((*float32)(unsafe.Pointer(&buf[0])), N)

	// mean and stddev within sampling tolerance (se ~ stddev/sqrt(N))
	var sum float64
	for _, v := range vals {
		sum += float64(v)
	}
	gotMean := sum / N
	seMean := float64(stddev) / math.Sqrt(N)
	if math.Abs(gotMean-mean) > 5*seMean {
		t.Errorf("mean %v too far from %v (se=%v)", gotMean, mean, seMean)
	}

	var varsum float64
	for _, v := range vals {
		dv := float64(v) - gotMean
		varsum += dv * dv
	}
	gotStd := math.Sqrt(varsum / (N - 1))
	if math.Abs(gotStd-float64(stddev)) > 0.02*float64(stddev) {
		t.Errorf("stddev %v too far from %v", gotStd, stddev)
	}
	t.Logf("RNG: N=%d mean=%.4f (target %.1f, se=%.4f) stddev=%.4f (target %.1f)",
		N, gotMean, mean, seMean, gotStd, stddev)

	// different seed => different sequence
	tok2, err := pool.Alloc(int64(N) * 4)
	if err != nil {
		t.Fatal(err)
	}
	if err := GenerateNormal(pool, tok2, N, mean, stddev, 43); err != nil {
		t.Fatal(err)
	}
	d.Sync()
	buf2 := make([]byte, N*4)
	if err := pool.DtoH(buf2, tok2); err != nil {
		t.Fatal(err)
	}
	same := true
	for i := 0; i < 64; i++ {
		if buf[i] != buf2[i] {
			same = false
			break
		}
	}
	if same {
		t.Error("different seeds produced identical output")
	}
}

func TestDeviceCountVulkan(t *testing.T) {
	n := DeviceCount()
	if n < 1 {
		t.Fatalf("DeviceCount() = %d, want >= 1 on a machine with a GPU", n)
	}
	t.Logf("DeviceCount = %d", n)
}
