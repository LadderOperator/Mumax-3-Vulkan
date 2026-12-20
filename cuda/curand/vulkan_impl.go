//go:build vulkan

// Vulkan equivalents of the curand functions the engine uses
// (engine/temperature.go thermal noise).
//
// cuRAND is replaced by a Philox4x32-10 counter-based RNG shader with a
// Box-Muller transform (vulkan/shaders/rng.comp, dispatched by
// vulkan.GenerateNormal). Guarantees:
//   - same seed => bit-identical sequence (counter-based, no state),
//   - statistically correct N(mean, stddev²) samples,
//   - NOT bit-identical to cuRAND, which mumax3 does not require.
//
// Generator keeps the opaque uintptr handle type of the CUDA version so
// engine code like `if b.generator == 0` keeps compiling; the seed lives in
// a small registry keyed by the handle.

package curand

import (
	"sync"
	"unsafe"

	"github.com/mumax/3/vulkan"
)

// Generator is an opaque handle, mirroring the CUDA version's type.
type Generator uintptr

// RngType mirrors the CUDA enum; all types map to the same Philox RNG,
// which is what mumax3 needs (only PSEUDO_DEFAULT is used by the engine).
type RngType int

const (
	PSEUDO_DEFAULT RngType = iota
	PSEUDO_XORWOW
)

type genState struct {
	rngType RngType
	seed    int64
}

var (
	genMu   sync.Mutex
	gens    = map[uintptr]*genState{}
	nextGen uintptr
)

// CreateGenerator creates a new generator. The rngType is accepted for
// API compatibility; the Vulkan backend always uses the Philox RNG.
func CreateGenerator(rngType RngType) Generator {
	genMu.Lock()
	defer genMu.Unlock()
	nextGen++
	h := nextGen
	gens[h] = &genState{rngType: rngType}
	return Generator(h)
}

// SetSeed sets the generator seed. Same seed => same sequence.
func (g *Generator) SetSeed(seed int64) {
	genMu.Lock()
	defer genMu.Unlock()
	st := gens[uintptr(*g)]
	if st == nil {
		panic("curand (vulkan): invalid generator handle")
	}
	st.seed = seed
}

// GenerateNormal writes n samples from N(mean, stddev²) to the GPU buffer
// at `output` (a cuda pool token).
//
// cuRAND semantics: a generator's sequence continues across calls, so each
// GenerateNormal draws the next independent block. The engine relies on this
// (engine/temperature.go redraws the thermal noise every step, three times
// per step for the three components). The Philox RNG is stateless, so the
// state is emulated by advancing the seed with an LCG step after each call:
// the first call uses the seed exactly (so "same seed => same first block"
// still holds), and every subsequent call draws a fresh, deterministic block.
func (g Generator) GenerateNormal(output uintptr, n int64, mean, stddev float32) {
	genMu.Lock()
	st := gens[uintptr(g)]
	if st == nil {
		genMu.Unlock()
		panic("curand (vulkan): invalid generator handle")
	}
	seed := uint64(st.seed)
	// Knuth's LCG step (same constants as Numerical Recipes / PCG): a full
	// 64-bit period scrambler, so consecutive seeds yield unrelated blocks.
	st.seed = st.seed*6364136223846793005 + 1442695040888963407
	genMu.Unlock()

	pool := vulkan.ActivePool()
	if err := vulkan.GenerateNormal(pool, unsafe.Pointer(output), int(n), mean, stddev, seed); err != nil {
		panic(err)
	}
}
