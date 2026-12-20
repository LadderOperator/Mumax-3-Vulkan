package vulkan

// Smoke test: verifies the Vulkan runtime ported into the 3-master module can
// drive mumax3's *real* data.Slice and data.Mesh through the unified-memory
// (mapped) path on an APU.
//
// It wires data.EnableGPU to a MemPool — the same five functions that
// cuda.NewSlice injects on CUDA — then exercises CPU->GPU, GPU->CPU and
// GPU->GPU copies plus a real data.Mesh. This is the memory-layer foundation
// the cuda-compat engine integration builds on.

import (
	"testing"
	"unsafe"

	"github.com/mumax/3/data"
)

func TestSmokeApuMemoryPath(t *testing.T) {
	d, err := New()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	defer d.Destroy()
	t.Logf("device: %s", d.Name())

	pool, err := NewMemPool(d, 64<<20, nil)
	if err != nil {
		t.Fatalf("NewMemPool: %v", err)
	}
	defer pool.Close()
	t.Logf("memory policy: %s", pool.Policy())

	// Wire mumax3's data package to Vulkan (mirrors cuda/slice.go newSlice).
	data.EnableGPU(
		func(p unsafe.Pointer) { pool.Free(p) },
		func(unsafe.Pointer) {}, // memFreeHost: host memory is Go-managed
		func(dst, src unsafe.Pointer, bytes int64) { // GPU->GPU
			buf := make([]byte, bytes)
			if err := pool.DtoH(buf, src); err != nil {
				panic(err)
			}
			if err := pool.HtoD(dst, buf); err != nil {
				panic(err)
			}
		},
		func(dst, src unsafe.Pointer, bytes int64) { // GPU->CPU
			if err := pool.DtoH(unsafe.Slice((*byte)(dst), int(bytes)), src); err != nil {
				panic(err)
			}
		},
		func(dst, src unsafe.Pointer, bytes int64) { // CPU->GPU
			if err := pool.HtoD(dst, unsafe.Slice((*byte)(src), int(bytes))); err != nil {
				panic(err)
			}
		},
	)

	size := [3]int{16, 16, 4}
	nComp := 3
	length := size[0] * size[1] * size[2]

	ix := func(i int) (int, int, int) {
		return i % size[0], (i / size[0]) % size[1], i / (size[0] * size[1])
	}

	// CPU source with known values.
	cpu := data.NewSlice(nComp, size)
	for c := 0; c < nComp; c++ {
		for i := 0; i < length; i++ {
			a, b, cc := ix(i)
			cpu.Set(c, a, b, cc, float64(c*1000+i))
		}
	}

	// GPU slice allocated the way cuda.NewSlice does.
	ptrs := make([]unsafe.Pointer, nComp)
	for c := range ptrs {
		p, err := pool.Alloc(int64(length) * 4)
		if err != nil {
			t.Fatalf("Alloc: %v", err)
		}
		if err := pool.Memset(p, 0, int64(length)*4); err != nil {
			t.Fatalf("Memset: %v", err)
		}
		ptrs[c] = p
	}
	gpu := data.SliceFromPtrs(size, data.GPUMemory, ptrs)

	// CPU -> GPU -> CPU round trip.
	data.Copy(gpu, cpu)
	back := data.NewSlice(nComp, size)
	data.Copy(back, gpu)

	bad := 0
	for c := 0; c < nComp; c++ {
		for i := 0; i < length; i++ {
			a, b, cc := ix(i)
			if got := back.Get(c, a, b, cc); got != float64(c*1000+i) {
				bad++
			}
		}
	}
	if bad != 0 {
		t.Fatalf("round-trip: %d/%d mismatched", bad, nComp*length)
	}
	t.Logf("CPU->GPU->CPU round-trip: %d cells OK", nComp*length)

	// GPU -> GPU copy (memCpy path).
	p2 := make([]unsafe.Pointer, nComp)
	for c := range p2 {
		q, err := pool.Alloc(int64(length) * 4)
		if err != nil {
			t.Fatalf("Alloc2: %v", err)
		}
		p2[c] = q
	}
	gpu2 := data.SliceFromPtrs(size, data.GPUMemory, p2)
	data.Copy(gpu2, gpu)
	g2back := data.NewSlice(nComp, size)
	data.Copy(g2back, gpu2)
	for c := 0; c < nComp; c++ {
		for i := 0; i < length; i++ {
			a, b, cc := ix(i)
			if g2back.Get(c, a, b, cc) != cpu.Get(c, a, b, cc) {
				t.Fatalf("GPU->GPU copy mismatch at comp %d cell %d", c, i)
			}
		}
	}
	t.Logf("GPU->GPU copy: %d cells OK", nComp*length)

	// Real data.Mesh (what the engine builds grids from).
	mesh := data.NewMesh(size[0], size[1], size[2], 2e-9, 3e-9, 4e-9, 0, 0, 0)
	if mesh.Size() != size || mesh.NCell() != length {
		t.Fatalf("mesh: %v NCell=%d", mesh.Size(), mesh.NCell())
	}
	t.Logf("data.Mesh OK: %v NCell=%d PBC_code=%d", mesh.Size(), mesh.NCell(), mesh.PBC_code())
}