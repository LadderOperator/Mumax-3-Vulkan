//go:build vulkan

package cuda

// Dispatch microbenchmark: isolates the per-dispatch API overhead (bind +
// descriptor set + command buffer + submit + vkQueueWaitIdle) from GPU
// compute time, by running the cheapest kernel (madd2) at several sizes.
//
// Run:
//   go test -tags vulkan -run '^$' -bench BenchmarkDispatch -benchtime=0.3s ./cuda/

import (
	"fmt"
	"testing"
	"unsafe"

	"github.com/mumax/3/data"
)

func BenchmarkDispatch(b *testing.B) {
	Init(0)
	sizes := []int{1024, 65536, 1 << 20, 4 << 20}
	for _, n := range sizes {
		b.Run(fmt.Sprintf("madd2_N%d", n), func(b *testing.B) {
			dst := NewSlice(1, [3]int{n, 1, 1})
			src1 := NewSlice(1, [3]int{n, 1, 1})
			src2 := NewSlice(1, [3]int{n, 1, 1})
			defer dst.Free()
			defer src1.Free()
			defer src2.Free()
			h := data.NewSlice(1, [3]int{n, 1, 1})
			hh := h.Host()[0]
			for i := range hh {
				hh[i] = float32(i%13) - 6
			}
			data.Copy(src1, h)
			data.Copy(src2, h)

			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				k_madd2_async(dst.DevPtr(0), src1.DevPtr(0), 2.0, src2.DevPtr(0), 3.0, n, &config{})
			}
			b.StopTimer()
		})
	}

	// Pure API overhead probe: dispatch a 1-element madd2. GPU time ~0, so
	// what remains is bind/descriptor/cmd-buf/submit/waitidle + glue.
	b.Run("madd2_N1_overhead", func(b *testing.B) {
		dst := NewSlice(1, [3]int{1, 1, 1})
		src1 := NewSlice(1, [3]int{1, 1, 1})
		src2 := NewSlice(1, [3]int{1, 1, 1})
		defer dst.Free()
		defer src1.Free()
		defer src2.Free()
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			k_madd2_async(dst.DevPtr(0), src1.DevPtr(0), 2.0, src2.DevPtr(0), 3.0, 1, &config{})
		}
		b.StopTimer()
	})

	// Same, but calling the runtime layer directly (no glue push packing),
	// to attribute overhead between cuda/ glue and vulkan/ dispatch.
	// Rebinds per iteration, mirroring vkRun's bind->dispatch->free shape;
	// re-dispatching one Bindings while its submission is in flight would
	// serialize on the ring fence (defensive path), which is not the
	// production pattern.
	b.Run("raw_DispatchGrid_overhead", func(b *testing.B) {
		prog := vkLoad("madd2", 3, 12, 64)
		tok := MemAlloc(4)
		push := []byte{0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0}
		dev := vkDev
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			bindings := vkBindAll(prog, []unsafe.Pointer{tok, tok, tok})
			if err := dev.DispatchGrid(prog, bindings, push, 64, 1); err != nil {
				b.Fatal(err)
			}
			bindings.Free()
		}
		b.StopTimer()
	})

	// A realistic per-timestep burst: the sequence of kernels an euler step
	// issues (exchange-like stencil + a few pointwise + a reduce), measured
	// end-to-end on a 128x128x32 grid.
	b.Run("euler_burst_128x128x32", func(b *testing.B) {
		const Nx, Ny, Nz = 128, 128, 32
		n := Nx * Ny * Nz
		mk := func() *data.Slice {
			s := NewSlice(1, [3]int{Nx, Ny, Nz})
			h := data.NewSlice(1, [3]int{Nx, Ny, Nz})
			hh := h.Host()[0]
			for i := range hh {
				hh[i] = float32(i%17) - 8
			}
			data.Copy(s, h)
			return s
		}
		bx, by, bz := mk(), mk(), mk()
		mx, my, mz := mk(), mk(), mk()
		tx, ty, tz := mk(), mk(), mk()
		hx, hy, hz := mk(), mk(), mk()
		red := NewSlice(1, [3]int{1, 1, 1})
		defer func() {
			for _, s := range []*data.Slice{bx, by, bz, mx, my, mz, tx, ty, tz, hx, hy, hz, red} {
				s.Free()
			}
		}()
		cfg1 := make1DConf(n)
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			// stencil (shiftx: 2 bindings, 3D grid)
			k_shiftx_async(bx.DevPtr(0), mx.DevPtr(0), Nx, Ny, Nz, 1, 0, 0, cfg1)
			// torque (9 bindings, 1D)
			k_lltorque2_async(tx.DevPtr(0), ty.DevPtr(0), tz.DevPtr(0),
				mx.DevPtr(0), my.DevPtr(0), mz.DevPtr(0),
				hx.DevPtr(0), hy.DevPtr(0), hz.DevPtr(0), nil, 1.0, n, cfg1)
			// madd update (3 kernels)
			k_madd3_async(mx.DevPtr(0), tx.DevPtr(0), -1e-12, bx.DevPtr(0), 1e-12, mx.DevPtr(0), 1.0, n, cfg1)
			k_madd3_async(my.DevPtr(0), ty.DevPtr(0), -1e-12, by.DevPtr(0), 1e-12, my.DevPtr(0), 1.0, n, cfg1)
			k_madd3_async(mz.DevPtr(0), tz.DevPtr(0), -1e-12, bz.DevPtr(0), 1e-12, mz.DevPtr(0), 1.0, n, cfg1)
			// grid-stride reduce (reads cfg.Grid)
			k_reducemaxabs_async(mx.DevPtr(0), red.DevPtr(0), 0, n, cfg1)
		}
		b.StopTimer()
	})
}