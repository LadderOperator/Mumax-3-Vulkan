//go:build vulkan

// Vulkan backend: initialization and global state.
//
// This file (and the other vk_*.go files) is the Vulkan counterpart of the
// cu-dependent files in this package (init.go, alloc.go, slice.go, ...),
// which carry `//go:build !vulkan`. The engine-facing API is identical, so
// every backend-agnostic file in this package and everything in engine/
// compiles unchanged against either backend.

package cuda

import (
	"fmt"
	"log"
	"os"
	"runtime"
	"strconv"

	"github.com/mumax/3/data"
	"github.com/mumax/3/vulkan"
)

var (
	DriverVersion int // Vulkan driver version (unused by the engine beyond display)
	DevName       string
	TotalMem      int64
	GPUInfo       string
	Synchronous   bool // for debug: synchronize at every kernel launch

	// UseCC mirrors fatbin.go's variable (excluded under the vulkan tag).
	// There is no PTX on Vulkan; cmd/mumax3/main.go only prints it.
	UseCC = 0

	// cudaCtx mirrors the CUDA context variable name used by conv_mfm.go /
	// conv_demag.go (cudaCtx.SetCurrent()). On Vulkan there is one global
	// queue, so SetCurrent is a no-op.
	cudaCtx *vkCtx

	// The Vulkan runtime: one device + one memory pool for everything.
	vkDev  *vulkan.Device
	vkPool *vulkan.MemPool
)

// vkCtx is the Vulkan stand-in for cu.Context.
type vkCtx struct{}

// SetCurrent is a no-op: Vulkan work all goes through the single global queue.
func (c *vkCtx) SetCurrent() {}

// defaultPoolBytes is the fallback capacity when the device reports no
// device-local heap at all (e.g. a software rasterizer). It is NOT a cap on
// real devices: those size their pool from the reported heap (see
// poolCandidates).
const defaultPoolBytes = 2 << 30

// poolCandidates returns decreasing pool sizes to try, largest first.
//
// There is deliberately NO artificial cap: the pool starts at the full
// device-local heap and only shrinks if the driver refuses an oversized
// reservation (which can happen on unified-memory devices when a single
// multi-GB mapped allocation fails). How much memory a simulation needs is
// the user's concern — estimated from the mesh scale, or pinned exactly with
// MUMAX3_VK_POOL_MB. The code does not second-guess it; an out-of-memory
// condition surfaces as a clean "MemPool: out of space" error from Alloc.
func poolCandidates(total uint64) []uint64 {
	size := total
	if v := os.Getenv("MUMAX3_VK_POOL_MB"); v != "" {
		if mb, err := strconv.ParseUint(v, 10, 64); err == nil && mb > 0 {
			size = mb << 20
		}
	}
	// Graceful degradation: shrink by 3/4 per step until the reservation is
	// accepted, down to an 8 MiB floor. The first accepted size lands within
	// 25% of the driver's real per-allocation ceiling (the step above it was
	// refused), versus up to 50% undershoot with halving or 33% with 2/3.
	// The extra steps are cheap — a refused vkAllocateMemory returns
	// immediately — and only happen at init, and only when the full-size
	// reservation was refused.
	out := []uint64{size}
	for s := size * 3 / 4; s >= 8<<20; s = s * 3 / 4 {
		out = append(out, s)
	}
	if out[len(out)-1] > 8<<20 {
		out = append(out, 8<<20)
	}
	return out
}

// Init initializes the Vulkan backend. The gpu index is accepted for
// signature compatibility with the CUDA backend; device selection is done by
// the vulkan package (discrete > integrated, CPU rasterizer skipped).
func Init(gpu int) {
	if vkDev != nil {
		return // needed for tests
	}
	if gpu != 0 {
		log.Printf("vulkan backend: gpu index %d ignored (single-device selection)", gpu)
	}

	runtime.LockOSThread()

	// Shared process-wide device: cuda/cu's Vulkan shim (MemGetInfo etc.)
	// uses the same one, so we create exactly one Vulkan instance.
	d, err := vulkan.DefaultDevice()
	if err != nil {
		log.Fatal("vulkan init: ", err)
	}

	total := d.TotalMem()
	if total == 0 {
		// No device-local heap reported (e.g. software rasterizer): fall back
		// to a conservative default so the engine can still run small meshes.
		total = defaultPoolBytes
	}

	// MUMAX3_VK_POLICY forces the memory policy, for validating a path on
	// hardware that would otherwise auto-detect differently -- e.g. exercise
	// the staged (discrete-GPU) code path on a unified-memory APU. Unset or
	// "auto" keeps DetectPolicy's choice.
	var forcePolicy *vulkan.MemPolicy
	switch os.Getenv("MUMAX3_VK_POLICY") {
	case "staged":
		fp := vulkan.PolicyStaged
		forcePolicy = &fp
	case "mapped":
		fp := vulkan.PolicyMapped
		forcePolicy = &fp
	}

	// Try decreasing pool sizes: a huge single mapped reservation can fail
	// on unified-memory devices even when the heap is reported large.
	var pool *vulkan.MemPool
	for _, cand := range poolCandidates(total) {
		pool, err = vulkan.NewMemPool(d, cand, forcePolicy)
		if err != nil && os.Getenv("MUMAX3_VK_POOL_DEBUG") != "" {
			log.Printf("vulkan: pool candidate %dMB refused: %v", cand>>20, err)
		}
		if err == nil {
			if cand < total {
				log.Printf("vulkan: memory pool reduced to %dMB (%dMB device-local; a larger reservation was refused)", cand>>20, total>>20)
			}
			break
		}
	}
	if err != nil {
		log.Fatal("vulkan mempool: ", err)
	}

	vkDev = d
	vkPool = pool
	cudaCtx = &vkCtx{}

	// Register the pool so cuda/curand (and anything else) can reach it.
	vulkan.SetActivePool(pool)

	DevName = d.Name()
	TotalMem = int64(total)
	DriverVersion = 1
	GPUInfo = fmt.Sprintf("%s(%dMB), Vulkan backend, mem: %s",
		DevName, pool.Total()/(1024*1024), pool.Policy())

	// Hand the five memory functions to mumax3's data package, exactly like
	// the CUDA backend does in newSlice.
	data.EnableGPU(memFree, memFreeHost, MemCpy, MemCpyDtoH, MemCpyHtoD)

	if Synchronous {
		log.Println("DEBUG: synchronized Vulkan calls")
	}
}

// Sync blocks until the GPU is idle.
// This is called before and after all memcopy operations between host and device.
func Sync() {
	if vkDev == nil {
		return
	}
	vkDev.Sync()
}
