//go:build vulkan

package cuda

// Microbenchmark that breaks fft3DR2CPlan.ExecAsync down into its components,
// to quantify how much of the cost is the (synchronous) VkFFT run vs the host
// transfers vs the CPU-side pad scatter. This tells us where an FFT
// optimization would actually pay off.
//
// Run:
//   go test -tags vulkan -run '^$' -bench BenchmarkFFTBreakdown -benchtime=0.3s ./cuda/

import (
	"fmt"
	"testing"

	"github.com/mumax/3/data"
	"github.com/mumax/3/vulkan"
)

func BenchmarkFFTBreakdown(b *testing.B) {
	Init(0)
	// Nz=1 matches the thin-film (2D) demag case; sizes bracket the workload
	// from small (bw_euler-class) to large (benchmark-class) grids.
	sizes := [][3]int{{256, 64, 1}, {1024, 1024, 1}, {2048, 2048, 1}}
	for _, sz := range sizes {
		Nx, Ny, Nz := sz[0], sz[1], sz[2]
		b.Run(fmt.Sprintf("%dx%dx%d", Nx, Ny, Nz), func(b *testing.B) {
			plan := newFFT3DR2C(Nx, Ny, Nz)
			defer plan.Free()

			// src filled with small values (avoid denormals/NaN skewing timing)
			host := data.NewSlice(1, [3]int{Nx, Ny, Nz})
			hh := host.Host()
			for i := range hh[0] {
				hh[0][i] = float32(i%7) - 3
			}
			src := NewSlice(1, [3]int{Nx, Ny, Nz})
			defer src.Free()
			data.Copy(src, host)

			ox, oy, oz := plan.OutputSizeFloats()
			dst := NewSlice(1, [3]int{ox, oy, oz})
			defer dst.Free()

			Hs := hStride(Nx)
			N := prod3(Nx, Ny, Nz)
			dev := plan.dev

			// warmup (also validates DtoH/HtoD/Upload/Download don't error)
			plan.ExecAsync(src, dst)

			b.Run("0_total_ExecAsync", func(b *testing.B) {
				for i := 0; i < b.N; i++ {
					plan.ExecAsync(src, dst)
				}
			})
			b.Run("1_vkfft_RunBuffer", func(b *testing.B) {
				for i := 0; i < b.N; i++ {
					plan.plan.RunBuffer(plan.buf, false)
				}
			})
			b.Run("2_cpu_pad_scatter", func(b *testing.B) {
				srcB := make([]byte, N*4)
				vulkan.ActivePool().DtoH(srcB, src.DevPtr(0))
				srcF := bytesF32(srcB)
				padB := make([]byte, Hs*Ny*Nz*4)
				padF := bytesF32(padB)
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					for z := 0; z < Nz; z++ {
						for y := 0; y < Ny; y++ {
							for x := 0; x < Nx; x++ {
								padF[x+y*Hs+z*Hs*Ny] = srcF[x+y*Nx+z*Nx*Ny]
							}
						}
					}
				}
			})
			b.Run("3_xfer_dtoh_src", func(b *testing.B) {
				srcB := make([]byte, N*4)
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					vulkan.ActivePool().DtoH(srcB, src.DevPtr(0))
				}
			})
			b.Run("4_xfer_upload", func(b *testing.B) {
				padB := make([]byte, Hs*Ny*Nz*4)
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					dev.Upload(plan.buf, padB)
				}
			})
			b.Run("5_xfer_download", func(b *testing.B) {
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					_, _ = dev.Download(plan.buf)
				}
			})
			b.Run("6_xfer_htod_dst", func(b *testing.B) {
				spec := make([]byte, plan.OutputLen()*4)
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					vulkan.ActivePool().HtoD(dst.DevPtr(0), spec)
				}
			})
		})
	}
}