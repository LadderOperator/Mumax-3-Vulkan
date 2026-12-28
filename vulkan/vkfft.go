//go:build vulkan

// VkFFT binding for the Vulkan backend (M2d).
//
// VkFFT is a header-only C++ template library, so cgo cannot consume it
// directly. vkfft-shim/ compiles it into libvkfftshim.a behind a stable
// plain-C ABI (borrowing the caller's Vulkan objects); this file binds that
// ABI. The shim and its prebuilt library are vendored under
// 3-master/vkfft-shim/ (header + build/libvkfftshim.a); rebuild with
// vkfft-shim/build.sh if the toolchain changes.
//
// Ported from the validated vkbackend/vkfft.go. The Device struct here carries
// the same Vulkan handles (inst/phys/dev/queue/pool) the shim borrows, and
// Device.Alloc / Device.Upload / Device.Download provide the buffer I/O.

package vulkan

/*
// The shim header sits beside the VkFFT sources; this include path is
// repo-relative so it resolves on every platform. The shim's link flags and
// its dependencies (shaderc/glslang, the Vulkan loader) are platform-specific
// and live in cgo_unix.go / cgo_windows.go; the Vulkan/shaderc include path
// comes from CGO_CFLAGS (build.proj on Windows, vkfft-shim/build.sh on Linux).
#cgo CFLAGS: -I${SRCDIR}/../vkfft-shim
#include <stdlib.h>
#include <vulkan/vulkan.h>
#include "vkfft_shim.h"
*/
import "C"

import (
	"errors"
	"fmt"
	"log"
	"os"
	"runtime"
	"sync"
	"unsafe"
)

var shimInitOnce bool

// quirkLogOnce limits the "applying workaround" log to one line per process
// (the first FFT plan is created once per device/profile, not per FFT plan).
var quirkLogOnce sync.Once

// logQuirks prints which named workarounds are active for this device, so
// users reproducing a problem can tell whether they are on the normal path or
// a workaround path, and which source selected it. Unknown MUMAX3_VK_WA names
// are reported (and ignored) rather than silently swallowed.
func logQuirks(d *Device, q resolvedQuirks) {
	quirkLogOnce.Do(func() {
		for _, name := range q.Unknown {
			log.Printf("vk: unknown workaround %q in MUMAX3_VK_WA (ignored)", name)
		}
		for _, name := range q.Enabled {
			src := ""
			if q.Source == "env" {
				src = ", forced by MUMAX3_VK_WA"
			}
			log.Printf("vk: applying workaround %q (device 0x%04x:0x%04x, %s%s)",
				name, d.vendorID, d.deviceID, runtime.GOOS, src)
		}
	})
}

// InitVkFFT initialises the runtime shader compiler that VkFFT uses to build
// its FFT kernels. Call once before creating any FFT plan; safe from multiple
// goroutines (only the first call does anything).
func InitVkFFT() error {
	if shimInitOnce {
		return nil
	}
	if r := C.vkfft_shim_init(); r != 0 {
		return errors.New("vkfft_shim_init: glslang initialisation failed")
	}
	shimInitOnce = true
	return nil
}

// ShutdownVkFFT releases the runtime shader compiler.
func ShutdownVkFFT() {
	if shimInitOnce {
		C.vkfft_shim_shutdown()
		shimInitOnce = false
	}
}

// FFTPlanSizeBytes returns the working-buffer size a plan of this shape needs.
// Pure computation — no Vulkan device required. VkFFT uses whatever size the
// caller supplies rather than computing one itself, so this must be queried
// before the buffer is allocated. sizes has 1..3 entries (length per axis).
func FFTPlanSizeBytes(sizes []int, performR2C bool) (uint64, error) {
	if len(sizes) < 1 || len(sizes) > 3 {
		return 0, errors.New("FFT plan needs 1..3 sizes")
	}
	var out C.ulonglong
	cs := make([]C.int, len(sizes))
	for i, v := range sizes {
		cs[i] = C.int(v)
	}
	if r := C.vkfft_shim_size(C.int(len(sizes)), &cs[0], b2i(performR2C), &out); r != 0 {
		return 0, fmt.Errorf("vkfft_shim_size: error code %d", int32(r))
	}
	return uint64(out), nil
}

// VkFFTVersion returns the underlying VkFFT version.
func VkFFTVersion() string { return C.GoString(C.vkfft_shim_version()) }

// FFTPlan is a configured VkFFT plan bound to a Vulkan device. The plan
// borrows the Device's Vulkan objects; the Device must outlive it.
type FFTPlan struct {
	dev   *Device
	fence C.VkFence
	plan  *C.VkfftShimPlan
	// BufferFloats is how many floats the working buffer must hold.
	BufferFloats uint64
}

// NewFFTPlan creates an FFT plan operating on an already-allocated buffer.
//
// Call FFTPlanSizeBytes first, allocate that many bytes (Device.Alloc), then
// pass the buffer in: VkFFT consumes whatever size it is given. performR2C
// selects real-to-complex mode (halves memory — what mumax3's demag uses).
// normalize scales the inverse transform by 1/N; mumax3's cufft path is
// UNSCALED (it compensates with 1/N in scaleRealParts), so pass false to match.
//
// The plan borrows the Device's Vulkan objects and creates its own VkFence
// (VkFFT needs one internally for LUT allocation); Close releases it.
func (d *Device) NewFFTPlan(sizes []int, performR2C, normalize bool, buffer *Buffer) (*FFTPlan, error) {
	if err := InitVkFFT(); err != nil {
		return nil, err
	}
	if len(sizes) < 1 || len(sizes) > 3 {
		return nil, errors.New("FFT plan needs 1..3 sizes")
	}
	if buffer == nil {
		return nil, errors.New("FFT plan needs an allocated buffer")
	}

	// Named workarounds for this device (quirks table + MUMAX3_VK_WA override).
	quirks := resolveQuirks(os.Getenv("MUMAX3_VK_WA"), runtime.GOOS, d.vendorID, d.deviceID)
	logQuirks(d, quirks)
	fftNswap := hasQuirk(quirks.Enabled, waFFTNswap)

	// initializeVkFFT() submits its own LUT-upload commands; drain any open
	// batch first so queue/command-pool state is clean.
	d.Sync()

	var fence C.VkFence
	var fci C.VkFenceCreateInfo
	fci.sType = C.VK_STRUCTURE_TYPE_FENCE_CREATE_INFO
	if r := C.vkCreateFence(d.dev, &fci, nil, &fence); r != C.VK_SUCCESS {
		return nil, fmt.Errorf("vkCreateFence: %d", int32(r))
	}

	p := &FFTPlan{dev: d, fence: fence}

	csizes := make([]C.int, len(sizes))
	for i, v := range sizes {
		csizes[i] = C.int(v)
	}

	var actual C.ulonglong
	r := C.vkfft_shim_create(
		unsafe.Pointer(&d.inst),
		unsafe.Pointer(&d.phys),
		unsafe.Pointer(&d.dev),
		unsafe.Pointer(&d.queue),
		unsafe.Pointer(&d.pool),
		unsafe.Pointer(&fence),
		C.int(len(sizes)),
		&csizes[0],
		b2i(performR2C), b2i(normalize), b2i(fftNswap),
		unsafe.Pointer(&buffer.handle),
		C.ulonglong(buffer.size),
		&p.plan, &actual,
	)
	if r != 0 {
		C.vkDestroyFence(d.dev, fence, nil)
		return nil, fmt.Errorf("vkfft_shim_create: %s (code %d)", shimLastError(nil), int32(r))
	}

	p.BufferFloats = uint64(actual) / 4
	runtime.SetFinalizer(p, (*FFTPlan).Close)
	return p, nil
}

func b2i(b bool) C.int {
	if b {
		return 1
	}
	return 0
}

// Run executes the plan forward (inverse=false) or inverse (inverse=true) on
// the given buffer, in place. buf must hold at least BufferFloats floats.
// Blocks until the GPU is idle. Kept for tests/diagnostic callers; the normal
// path uses RunBuffer, which records into the shared compute batch.
func (p *FFTPlan) Run(buf unsafe.Pointer, inverse bool) error {
	if p == nil || p.plan == nil {
		return errors.New("FFTPlan: not initialised")
	}
	if p.dev != nil {
		p.dev.Sync()
	}
	if r := C.vkfft_shim_run(p.plan, buf, b2i(inverse)); r != 0 {
		return fmt.Errorf("vkfft_shim_run: %s (code %d)", shimLastError(p.plan), int32(r))
	}
	return nil
}

// RunBuffer records the plan in place on a Vulkan buffer into the device's
// open compute-command batch. Ordering with surrounding kernels/copies is
// guaranteed by the single queue and the shared command buffer; the host
// observes results after Sync()/cuda.Sync()/host copies as usual.
func (p *FFTPlan) RunBuffer(b *Buffer, inverse bool) error {
	if p == nil || p.plan == nil {
		return errors.New("FFTPlan: not initialised")
	}
	if b == nil {
		return errors.New("FFTPlan: nil buffer")
	}
	d := p.dev
	d.ringMu.Lock()
	slot, _, err := d.beginBatchLocked()
	if err != nil {
		d.ringMu.Unlock()
		return err
	}
	*(*C.VkBuffer)(d.fftBufSlot) = b.handle
	cmdPtr := unsafe.Add(d.cmdHandles, uintptr(slot)*uintptr(sizeof[C.VkCommandBuffer]()))
	r := C.vkfft_shim_record(p.plan, d.fftBufSlot, b2i(inverse), cmdPtr)
	if r != 0 {
		d.ringMu.Unlock()
		return fmt.Errorf("vkfft_shim_record: %s (code %d)", shimLastError(p.plan), int32(r))
	}
	err = d.finishOpLocked(slot, p.BufferFloats)
	d.ringMu.Unlock()
	return err
}

// Close destroys the plan and its fence.
func (p *FFTPlan) Close() {
	if p == nil || p.plan == nil {
		return
	}
	if p.dev != nil {
		p.dev.Sync()
	}
	C.vkfft_shim_destroy(p.plan)
	p.plan = nil
	if p.dev != nil && p.fence != nil {
		C.vkDestroyFence(p.dev.dev, p.fence, nil)
		p.fence = nil
		p.dev = nil
	}
	runtime.SetFinalizer(p, nil)
}

func shimLastError(plan *C.VkfftShimPlan) string {
	msg := C.GoString(C.vkfft_shim_last_error(plan))
	if msg == "" {
		return "unknown error"
	}
	return msg
}
