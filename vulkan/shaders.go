package vulkan

// Compute shader sources for the Vulkan backend.
//
// The .comp files are the L1-validated GLSL ports of mumax3's CUDA kernels
// (migrated from vkbackend/testdata and vulkan-verify). They are embedded so
// the cuda package can load them at runtime without filesystem assumptions.

import (
	"embed"
	"fmt"
)

//go:embed shaders/*.comp
var shaderFS embed.FS

// ShaderSource returns the GLSL source of the named compute shader
// (shaders/<name>.comp).
func ShaderSource(name string) (string, error) {
	b, err := shaderFS.ReadFile("shaders/" + name + ".comp")
	if err != nil {
		return "", fmt.Errorf("vulkan: shader %q: %w", name, err)
	}
	return string(b), nil
}