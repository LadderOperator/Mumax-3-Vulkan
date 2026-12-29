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
float nextUp(float x) {
    uint u = floatBitsToUint(x);
    if ((u & 0x80000000u) == 0u) return uintBitsToFloat(u + 1u);
    return uintBitsToFloat(u - 1u);
}
float nextDown(float x) {
    uint u = floatBitsToUint(x);
    if ((u & 0x80000000u) == 0u) return uintBitsToFloat(u - 1u);
    return uintBitsToFloat(u + 1u);
}
float divCR(float a, float b) {
    if (b == 0.0) return 0.0;
    float q = a / b;
    // The hardware division may be off by up to a couple of ULPs. Step q
    // toward the exact quotient using the FMA residual, up to a few ULPs;
    // ties round to even.
    for (int i = 0; i < 4; i++) {
        float r = fma(-b, q, a);
        if (r == 0.0) break;
        bool up = (r > 0.0) == (b > 0.0);
        float qn = up ? nextUp(q) : nextDown(q);
        float rn = fma(-b, qn, a);
        float ar = abs(r), arn = abs(rn);
        if (arn < ar || (arn == ar && (floatBitsToUint(qn) & 1u) == 0u && (floatBitsToUint(q) & 1u) != 0u)) {
            q = qn;
        } else {
            break;
        }
    }
    return q;
}
`

// injectPrelude inserts shaderPrelude right after the shader's #version line.
// Matches both LF and CRLF checkouts: a Windows checkout with core.autocrlf
// gives "#version 450\r\n", which a literal "#version 450\n" lookup misses.
func injectPrelude(src string) string {
	i := strings.Index(src, "#version 450")
	if i < 0 {
		return src
	}
	nl := strings.IndexByte(src[i:], '\n')
	if nl < 0 {
		return src
	}
	cut := i + nl + 1
	return src[:cut] + shaderPrelude + src[cut:]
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
