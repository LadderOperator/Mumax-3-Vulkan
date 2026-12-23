//go:build vulkan && darwin

// macOS cgo link flags for the Vulkan backend (MoltenVK).
//
// Same role as cgo_unix.go, but ld64 (the Mach-O linker) has different flag
// syntax:
//   - no --start-group/--end-group (ld64 re-scans archives automatically),
//   - no -ldl/-lpthread/-lm (all in libSystem),
//   - libstdc++ is libc++ on macOS (the VkFFT shim and shaderc are C++).
//
// The Vulkan loader (libvulkan.dylib) picks up MoltenVK through
// VK_ICD_FILENAMES / a system-installed ICD manifest, and shaderc is the
// Vulkan SDK's libshaderc_combined.a (bundles glslang + SPIRV-Tools for the
// shim's runtime FFT-kernel compiler). Header/library search paths come from
// CGO_CFLAGS / CGO_LDFLAGS, as on Linux.
package vulkan

/*
#cgo LDFLAGS: -L${SRCDIR}/../vkfft-shim/build -lvkfftshim -lshaderc_combined -lvulkan -lc++
#include <stdlib.h>
*/
import "C"
