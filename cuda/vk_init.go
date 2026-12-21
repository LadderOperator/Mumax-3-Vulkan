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

// defaultPoolBytes is the fallback total reported when the device has no
// device-local heap at all (e.g. a software rasterizer), so the engine can
// still run small meshes. It is NOT a cap: with per-field allocations there is
// no shared pool, and a real device's working set is bounded only by system
// memory and the driver's per-allocation ceiling.
const defaultPoolBytes = 2 << 30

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

	// Per-field allocations: every Alloc is its own VkDeviceMemory, so there
	// is no shared pool to size or negotiate. MUMAX3_VK_POOL_MB (optional)
	// sets a soft budget on the summed allocations; unset means unlimited.
	poolBytes := uint64(0)
	if v := os.Getenv("MUMAX3_VK_POOL_MB"); v != "" {
		if mb, e := strconv.ParseUint(v, 10, 64); e == nil && mb > 0 {
			poolBytes = mb << 20
		}
	}
	pool, err := vulkan.NewMemPool(d, poolBytes, forcePolicy)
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
	GPUInfo = fmt.Sprintf("%s(%dMB), %s, Vulkan backend, mem: %s, Vulkan API %s",
		DevName, d.TotalMem()/(1024*1024), d.DeviceType(), pool.Policy(), d.APIVersion())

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
