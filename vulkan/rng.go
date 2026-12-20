package vulkan

/*
#include <vulkan/vulkan.h>
#include <string.h>
*/
import "C"

import (
	"encoding/binary"
	"fmt"
	"math"
	"sync"
	"unsafe"
)

// This file provides the pieces the cuda/ Vulkan backend needs on top of the
// core runtime: a process-wide default device (shared by cuda.Init and the
// cu shim), the active memory pool registry (so cuda/curand can reach the
// pool cuda.Init created), GPU device counting (cu.DeviceGetCount), and the
// seeded normal-distribution RNG (cuRAND replacement, M3).

// --- active pool registry --------------------------------------------------

var (
	activePoolMu sync.RWMutex
	activePool   *MemPool
)

// SetActivePool registers the process-wide memory pool. The cuda Vulkan
// backend calls it from cuda.Init so sub-packages (curand) can allocate and
// copy through the same pool the engine uses.
func SetActivePool(p *MemPool) {
	activePoolMu.Lock()
	defer activePoolMu.Unlock()
	activePool = p
}

// ActivePool returns the pool registered by SetActivePool, or nil.
func ActivePool() *MemPool {
	activePoolMu.RLock()
	defer activePoolMu.RUnlock()
	return activePool
}

// Device exposes the pool's device.
func (m *MemPool) Device() *Device { return m.dev }

// --- default device --------------------------------------------------------

var (
	defaultDevMu  sync.Mutex
	defaultDev    *Device
	defaultDevErr error
)

// DefaultDevice returns a process-wide device, creating it on first use.
// Sharing one device between cuda.Init and the cu shim avoids creating two
// Vulkan instances and two logical devices per process.
func DefaultDevice() (*Device, error) {
	defaultDevMu.Lock()
	defer defaultDevMu.Unlock()
	if defaultDev == nil && defaultDevErr == nil {
		defaultDev, defaultDevErr = New()
	}
	return defaultDev, defaultDevErr
}

// DeviceCount returns the number of physical GPU devices with a compute
// queue (CPU rasterizers and virtual GPUs are skipped). This is the Vulkan
// counterpart of cu.DeviceGetCount.
func DeviceCount() int {
	var ci C.VkInstanceCreateInfo
	ci.sType = C.VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO
	var inst C.VkInstance
	if r := C.vkCreateInstance(&ci, nil, &inst); r != C.VK_SUCCESS {
		return 0
	}
	defer C.vkDestroyInstance(inst, nil)

	var n C.uint32_t
	C.vkEnumeratePhysicalDevices(inst, &n, nil)
	if n == 0 {
		return 0
	}
	phys := make([]C.VkPhysicalDevice, n)
	C.vkEnumeratePhysicalDevices(inst, &n, &phys[0])

	count := 0
	for i := C.uint32_t(0); i < n; i++ {
		var props C.VkPhysicalDeviceProperties
		C.vkGetPhysicalDeviceProperties(phys[i], &props)
		if props.deviceType == C.VK_PHYSICAL_DEVICE_TYPE_CPU ||
			props.deviceType == C.VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU {
			continue
		}
		var nq C.uint32_t
		C.vkGetPhysicalDeviceQueueFamilyProperties(phys[i], &nq, nil)
		if nq == 0 {
			continue
		}
		qs := make([]C.VkQueueFamilyProperties, nq)
		C.vkGetPhysicalDeviceQueueFamilyProperties(phys[i], &nq, &qs[0])
		hasCompute := false
		for j := range qs {
			if qs[j].queueFlags&C.VK_QUEUE_COMPUTE_BIT != 0 {
				hasCompute = true
				break
			}
		}
		if hasCompute {
			count++
		}
	}
	return count
}

// --- normal-distribution RNG (cuRAND replacement) ---------------------------

const rngLocalSize = 64
const rngPushSize = 20 // {uint seedLo, uint seedHi, uint n, float mean, float stddev}

var (
	rngMu   sync.Mutex
	rngProg *Program
)

// rngProgram compiles (once) and returns the RNG pipeline.
func rngProgram() (*Program, error) {
	rngMu.Lock()
	defer rngMu.Unlock()
	if rngProg != nil {
		return rngProg, nil
	}
	src, err := ShaderSource("rng")
	if err != nil {
		return nil, err
	}
	// The program needs a device; create one lazily if none was registered.
	d := ActivePoolDevice()
	if d == nil {
		var derr error
		d, derr = DefaultDevice()
		if derr != nil {
			return nil, derr
		}
	}
	prog, err := d.NewProgram(src, 1, rngPushSize)
	if err != nil {
		return nil, err
	}
	rngProg = prog
	return prog, nil
}

// ActivePoolDevice returns the device of the active pool, or nil.
func ActivePoolDevice() *Device {
	if p := ActivePool(); p != nil {
		return p.dev
	}
	return nil
}

// GenerateNormal fills out[tok, tok+n*4) with n float32 samples from
// N(mean, stddev²).
//
// Deterministic: identical (seed, n) produce bit-identical output. The
// algorithm is a Philox4x32-10 counter hash + Box-Muller transform (see
// shaders/rng.comp); it is NOT bit-identical to cuRAND, which mumax3 does
// not require — engine/temperature.go only needs statistically correct,
// seed-reproducible thermal noise.
func GenerateNormal(pool *MemPool, tok unsafe.Pointer, n int, mean, stddev float32, seed uint64) error {
	if n <= 0 {
		return nil
	}
	if pool == nil {
		return fmt.Errorf("vulkan.GenerateNormal: no memory pool (call cuda.Init first)")
	}
	prog, err := rngProgram()
	if err != nil {
		return err
	}
	buf, err := pool.Bindable(tok, int64(n)*4)
	if err != nil {
		return err
	}
	bnd, err := prog.BindBuffers([]*Buffer{buf})
	if err != nil {
		return err
	}
	defer bnd.Free()

	push := make([]byte, rngPushSize)
	binary.LittleEndian.PutUint32(push[0:], uint32(seed))
	binary.LittleEndian.PutUint32(push[4:], uint32(seed>>32))
	binary.LittleEndian.PutUint32(push[8:], uint32(n))
	binary.LittleEndian.PutUint32(push[12:], math.Float32bits(mean))
	binary.LittleEndian.PutUint32(push[16:], math.Float32bits(stddev))

	// one invocation produces 2 samples
	inv := uint32((n + 1) / 2)
	return prog.dev.DispatchGrid(prog, bnd, push, rngLocalSize, inv)
}
