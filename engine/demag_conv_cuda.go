//go:build !vulkan

package engine

import (
	"github.com/mumax/3/cuda"
	"github.com/mumax/3/mag"
)

// newDemagConv initializes the demag convolution for the original CUDA backend
// exactly as before: load/calculate the whole host kernel and hand it to
// cuda.NewDemag.
func newDemagConv() *cuda.DemagConvolution {
	kernel := mag.DemagKernel(Mesh().Size(), Mesh().PBC(), Mesh().CellSize(), DemagAccuracy, *Flag_cachedir)
	return cuda.NewDemag(Mesh().Size(), Mesh().PBC(), kernel, *Flag_selftest)
}
