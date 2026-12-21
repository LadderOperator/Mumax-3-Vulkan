//go:build vulkan

package main

// portDisclaimer is printed in the startup banner (printVersion): the
// essentials of README.md "Disclaimer and limitations" for this Vulkan fork.
var portDisclaimer = []string{
	"Vulkan port: community backend for non-NVIDIA GPUs; results are not bit-identical to CUDA.",
	"Use at your own risk and verify numerical accuracy yourself (see README disclaimer).",
}