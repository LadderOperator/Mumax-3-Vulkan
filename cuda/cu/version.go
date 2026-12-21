//go:build !vulkan

package cu

// This file implements CUDA driver version management

//#include <cuda.h>
import "C"
import "fmt"

const CUDA_VERSION = C.CUDA_VERSION

// BackendVersion labels the compute backend in the startup banner (engine.UNAME).
func BackendVersion() string {
	return fmt.Sprintf("CUDA-%d.%d", CUDA_VERSION/1000, (CUDA_VERSION%1000)/10)
}

// Returns the CUDA driver version.
func Version() int {
	var version C.int
	err := Result(C.cuDriverGetVersion(&version))
	if err != SUCCESS {
		panic(err)
	}
	return int(version)
}
