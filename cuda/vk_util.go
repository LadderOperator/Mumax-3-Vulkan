//go:build vulkan

// Vulkan backend: kernel launch configuration and small helpers.
// Vulkan counterpart of util.go (which carries //go:build !vulkan because it
// uses cu.Dim3). The Vulkan glue ignores the launch configuration and derives
// workgroup counts from N, but the hand-written files in this package still
// build and pass a *config around, so the type and constructors are kept.

package cuda

import (
	"fmt"
)

// Vulkan launch parameters, mirroring util.go.
const (
	BlockSize    = 512
	TileX, TileY = 32, 32
	MaxGridSize  = 65535
)

// Block size for reduce kernels (reduce.h: REDUCE_BLOCKSIZE).
const REDUCE_BLOCKSIZE = 512

// Dim3 mirrors cu.Dim3 for Vulkan builds.
type Dim3 struct {
	X, Y, Z int
}

// cuda launch configuration (Vulkan: kept for API compatibility; dispatch
// geometry is derived from N inside the glue).
type config struct {
	Grid, Block Dim3
}

// Make a 1D kernel launch configuration suited for N threads.
func make1DConf(N int) *config {
	bl := Dim3{X: BlockSize, Y: 1, Z: 1}

	n2 := divUp(N, BlockSize) // N2 blocks left
	nx := divUp(n2, MaxGridSize)
	ny := divUp(n2, nx)
	gr := Dim3{X: nx, Y: ny, Z: 1}

	return &config{gr, bl}
}

// Make a 3D kernel launch configuration suited for N threads.
func make3DConf(N [3]int) *config {
	bl := Dim3{X: TileX, Y: TileY, Z: 1}

	nx := divUp(N[X], TileX)
	ny := divUp(N[Y], TileY)
	gr := Dim3{X: nx, Y: ny, Z: N[Z]}

	return &config{gr, bl}
}

// integer minimum
func iMin(a, b int) int {
	if a < b {
		return a
	}
	return b
}

// Integer division rounded up.
func divUp(x, y int) int {
	return ((x - 1) / y) + 1
}

const (
	X = 0
	Y = 1
	Z = 2
)

func checkSize(a interface {
	Size() [3]int
}, b ...interface {
	Size() [3]int
}) {
	sa := a.Size()
	for _, b := range b {
		if b.Size() != sa {
			panic(fmt.Sprintf("size mismatch: %v != %v", sa, b.Size()))
		}
	}
}
