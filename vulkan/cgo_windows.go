//go:build vulkan && windows

// Windows cgo link flags for the Vulkan backend.
//
// The whole Windows toolchain is MSVC-ABI: the VkFFT shim is compiled with
// cl.exe via vkfft-shim/build.vcxproj (MSBuild), and cgo is driven by the
// Visual Studio LLVM clang targeting x86_64-pc-windows-msvc with lld-link
// (Go >= 1.26; >= 1.27 avoids the -mthreads issue). Every library below is
// therefore MSVC COFF and links cleanly together.
//
// Dependencies come from vcpkg (manifest mode; see the repo-root
// vcpkg.json and build.proj). The vcpkg ports are all static except the
// Vulkan loader, so the link line is the flat set the pkg-config files of
// the shaderc/glslang ports spell out:
//
//   -lvkfftshim          the shim static library (vkfft-shim/build/vkfftshim.lib)
//   -lshaderc            shaderc C API used by compile.go (GLSL -> SPIR-V)
//   -lshaderc_util        shaderc's internal utility library (the SDK's
//                        shaderc_combined.lib bundles it; vcpkg's shaderc.lib
//                        does not, so its shaderc_util::* references resolve
//                        from here)
//   -lglslang            glslang C API used by the shim's VkFFT kernel
//                        compiler (glslang_c_interface); MachineIndependent
//                        and OSDependent are the glslang backend libraries
//                        the C API resolves into, and
//                        glslang-default-resource-limits carries its default
//                        resource limits.
//   -lSPIRV-Tools-opt    shaderc's SPIR-V optimizer dependency (per
//   -lSPIRV-Tools        shaderc.pc: "-lglslang -lSPIRV-Tools-opt -lSPIRV-Tools")
//   -lvulkan-1           Vulkan loader import library; vcpkg's vulkan-loader
//                        port is dynamic, so build.proj copies the matching
//                        vulkan-1.dll next to the exe.
//
// lld-link resolves static-library cycles iteratively, so (unlike the Unix
// path) no --start-group is needed. The repo-relative shim dir is added here;
// the vcpkg lib dir (vcpkg_installed/<triplet>/lib) is added via CGO_LDFLAGS
// by build.proj, so no absolute path is hardcoded in this source file.
package vulkan

/*
#cgo LDFLAGS: -L${SRCDIR}/../vkfft-shim/build -lvkfftshim -lshaderc -lshaderc_util -lglslang -lMachineIndependent -lOSDependent -lglslang-default-resource-limits -lSPIRV-Tools-opt -lSPIRV-Tools -lvulkan-1
#include <stdlib.h>
*/
import "C"