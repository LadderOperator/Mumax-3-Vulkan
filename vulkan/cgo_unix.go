//go:build vulkan && !windows && !darwin

// Unix (Linux/macOS) cgo link flags for the Vulkan backend.
//
// Only portable library names live here, so a system-installed Vulkan loader
// and shaderc link with a plain `go build -tags vulkan`. Non-standard install
// locations are supplied through the CGO_CFLAGS / CGO_LDFLAGS environment
// variables (see README and vkfft-shim/build.sh) and are never hardcoded.
//
//   -lvkfftshim       the shim static library (vkfft-shim/build/libvkfftshim.a)
//   -lshaderc_combined bundles glslang + SPIRV-Tools for the shim's runtime
//                     FFT-kernel compiler
//   -lvulkan          the Vulkan loader
//   -lstdc++ -lpthread -ldl -lm the Unix C++ runtime and system libraries
//
// libvkfftshim and libshaderc_combined reference each other's symbols, so they
// are linked inside a --start-group or the linker drops one before it has seen
// the other's needs.
package vulkan

/*
#cgo LDFLAGS: -Wl,--start-group -L${SRCDIR}/../vkfft-shim/build -lvkfftshim -lshaderc_combined -Wl,--end-group -lvulkan -lstdc++ -lpthread -ldl -lm
#include <stdlib.h>
*/
import "C"