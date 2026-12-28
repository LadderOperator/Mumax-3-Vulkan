package vulkan

// Compute shader sources for the Vulkan backend.
//
// The .comp files are the L1-validated GLSL ports of mumax3's CUDA kernels
// (migrated from vkbackend/testdata and vulkan-verify). They are embedded so
// the cuda package can load them at runtime without filesystem assumptions.

import (
	"embed"
	"fmt"
	"strings"
)

//go:embed shaders/*.comp
var shaderFS embed.FS

// shaderPrelude is prepended (after the #version line) to every compute
// shader. It provides helpers that make common float operations match CUDA's
// correctly-rounded IEEE arithmetic across GPU drivers.
const shaderPrelude = `
// Correctly-rounded fp32 division. GLSL "/" may compile to a ~1-ulp reciprocal
// approximation (e.g. Intel returns 1.0 for 1.0/0.99999994), while CUDA divides
// with exact rounding. Compare the quotient with its float neighbours using the
// exact residual a - b*q (fma) and pick the closest.
float divCR(float a, float b) {
    float q = a / b;
    if (b == 0.0) return 0.0;
    uint qb = floatBitsToUint(q);
    float q0 = uintBitsToFloat(qb - 1u);
    float q1 = uintBitsToFloat(qb + 1u);
    float r  = fma(-b, q,  a);
    float r0 = fma(-b, q0, a);
    float r1 = fma(-b, q1, a);
    if (abs(r0) < abs(r) || (abs(r0) == abs(r) && r < 0.0)) q = q0;
    else if (abs(r1) < abs(r) || (abs(r1) == abs(r) && r > 0.0)) q = q1;
    return q;
}
`

// injectPrelude inserts shaderPrelude right after the shader's #version line.
func injectPrelude(src string) string {
	const ver = "#version 450\n"
	i := strings.Index(src, ver)
	if i < 0 {
		return src
	}
	return src[:i+len(ver)] + shaderPrelude + src[i+len(ver):]
}

// ShaderSource returns the GLSL source of the named compute shader
// (shaders/<name>.comp), with the shared float helpers preluded.
func ShaderSource(name string) (string, error) {
	b, err := shaderFS.ReadFile("shaders/" + name + ".comp")
	if err != nil {
		return "", fmt.Errorf("vulkan: shader %q: %w", name, err)
	}
	return injectPrelude(string(b)), nil
}