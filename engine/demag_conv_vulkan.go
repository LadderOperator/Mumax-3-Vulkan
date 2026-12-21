//go:build vulkan

package engine

import (
	"github.com/mumax/3/cuda"
	"github.com/mumax/3/data"
	"github.com/mumax/3/mag"
	"github.com/mumax/3/util"
)

// newDemagConv initializes the demag convolution for the Vulkan backend.
//
// When a complete cached kernel is available, stream its components one at a
// time through cuda.NewDemagLazy instead of loading all upper-triangular
// components into host memory up front (4 x ~1 GiB at 8192^2). This keeps the
// host peak low on unified-memory iGPUs. The -paranoid self-test and cache
// misses fall back to the original eager path.
func newDemagConv() *cuda.DemagConvolution {
	inputSize := Mesh().Size()
	pbc := Mesh().PBC()
	cellsize := Mesh().CellSize()

	if !*Flag_selftest {
		if files, size, ok := mag.CachedDemagKernelInfo(inputSize, pbc, cellsize, DemagAccuracy, *Flag_cachedir); ok {
			load := func(i, j int) *data.Slice {
				fname := files[i][j]
				if fname == "" {
					return nil
				}
				k, err := mag.LoadKernel(fname)
				util.FatalErr(err)
				return k
			}
			return cuda.NewDemagLazy(inputSize, pbc, size, load)
		}
	}

	kernel := mag.DemagKernel(inputSize, pbc, cellsize, DemagAccuracy, *Flag_cachedir)
	return cuda.NewDemag(inputSize, pbc, kernel, *Flag_selftest)
}
