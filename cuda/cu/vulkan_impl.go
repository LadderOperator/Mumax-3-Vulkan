//go:build vulkan

// Vulkan equivalents of the cu functions the engine uses.
//
// The CUDA driver API is unavailable in Vulkan builds; the few cu symbols
// referenced outside cuda/ (engine/engine.go, engine/gui.go,
// engine/exchange.go, engine/lutdata.go, cmd/mumax3/queue.go) are provided
// here, backed by the github.com/mumax/3/vulkan package. Everything else in
// the cu package stays excluded by //go:build !vulkan.

package cu

import (
	"os"
	"strconv"
	"strings"
	"sync"

	"github.com/mumax/3/vulkan"
)

// CUDA_VERSION is display-only: engine.go formats it as "CUDA-%d.%d" using
// major = V/1000, minor = (V%1000)/10. We encode the Vulkan loader version
// (1.4) in the same slot: 10040. Nothing functional depends on this value.
const CUDA_VERSION = 10040

// Size constants, mirroring cu/memory.go.
const (
	SIZEOF_FLOAT32 = 4
	SIZEOF_FLOAT64 = 8
	SIZEOF_FLOAT   = 4
)

// Init is a no-op: Vulkan initializes lazily on first use.
// (Signature mirrors the CUDA version, cu/init.go.)
func Init(flags int) {}

var (
	devOnce sync.Once
	dev     *vulkan.Device
)

// defaultDev returns the shared Vulkan device, or nil if unavailable.
func defaultDev() *vulkan.Device {
	devOnce.Do(func() {
		d, err := vulkan.DefaultDevice()
		if err != nil {
			return // callers tolerate a nil device
		}
		dev = d
	})
	return dev
}

// MemGetInfo returns free and total GPU memory in bytes.
//
// Vulkan has no portable "free VRAM" query; on unified-memory devices the
// honest answer is the OS-available memory, capped by the device-local heap
// size. On discrete cards without such a query we fall back to (0, total).
func MemGetInfo() (free, total int64) {
	d := defaultDev()
	if d == nil {
		return 0, 0
	}
	total = int64(d.TotalMem())
	free = total
	if avail, ok := osMemAvailable(); ok && avail < total {
		free = avail
	}
	return free, total
}

// osMemAvailable reads MemAvailable from /proc/meminfo (Linux only).
func osMemAvailable() (int64, bool) {
	data, err := os.ReadFile("/proc/meminfo")
	if err != nil {
		return 0, false
	}
	for _, line := range strings.Split(string(data), "\n") {
		if strings.HasPrefix(line, "MemAvailable:") {
			f := strings.Fields(line)
			if len(f) >= 2 {
				if kb, err := strconv.ParseInt(f[1], 10, 64); err == nil {
					return kb * 1024, true
				}
			}
		}
	}
	return 0, false
}

// DeviceGetCount returns the number of GPU devices with a compute queue.
// (Mirrors cu.DeviceGetCount, used by cmd/mumax3/queue.go.)
func DeviceGetCount() int {
	return vulkan.DeviceCount()
}
