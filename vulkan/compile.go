package vulkan

/*
#cgo CFLAGS: -I/home/escience/local/usr/include -I/home/escience/src/llama.cpp-master/build-vk/vk-shaderc/include
#cgo LDFLAGS: -L/home/escience/local/lib -L/home/escience/src/llama.cpp-master/build-vk/vk-shaderc/lib/Release -lshaderc_combined -lstdc++ -lpthread -ldl -lm
#include <stdlib.h>
#include <shaderc/shaderc.h>
// cgo cannot see C enum constants directly, so alias the one we need via #define.
#define VKB_SHADERC_KIND_COMPUTE shaderc_glsl_compute_shader
*/
import "C"
import (
	"errors"
	"unsafe"
)

// CompileCompute compiles GLSL compute source into a SPIR-V binary module.
// This is the Vulkan replacement for mumax3's nvcc + fatbin step: one
// vendor-neutral binary instead of one PTX image per SM architecture.
func CompileCompute(src, entry string) ([]uint32, error) {
	comp := C.shaderc_compiler_initialize()
	if comp == nil {
		return nil, errors.New("shaderc_compiler_initialize failed")
	}
	defer C.shaderc_compiler_release(comp)

	csrc := C.CString(src)
	defer C.free(unsafe.Pointer(csrc))
	centry := C.CString(entry)
	defer C.free(unsafe.Pointer(centry))
	cfile := C.CString("kernel.comp")
	defer C.free(unsafe.Pointer(cfile))

	res := C.shaderc_compile_into_spv(
		comp, csrc, C.size_t(len(src)),
		C.VKB_SHADERC_KIND_COMPUTE, cfile, centry, nil)
	if res == nil {
		return nil, errors.New("shaderc_compile_into_spv returned nil")
	}
	defer C.shaderc_result_release(res)

	n := uint64(C.shaderc_result_get_length(res))
	if n == 0 {
		emsg := C.shaderc_result_get_error_message(res)
		if emsg != nil {
			return nil, errors.New("GLSL compile error: " + C.GoString(emsg))
		}
		return nil, errors.New("GLSL compile error: (empty SPIR-V, no message)")
	}

	spv := unsafe.Slice((*uint32)(unsafe.Pointer(C.shaderc_result_get_bytes(res))), n/4)
	out := make([]uint32, n/4)
	copy(out, spv)
	return out, nil
}

// zalloc returns zeroed C memory large enough to hold a struct of the given
// size. Vulkan structs carry pointers (pNext, pCode, pBindings, ...) which must
// live in C memory to satisfy cgo's pointer rules, and must be zero-initialized
// or the driver dereferences garbage.
func zalloc(size int) unsafe.Pointer {
	return C.calloc(1, C.size_t(size))
}
