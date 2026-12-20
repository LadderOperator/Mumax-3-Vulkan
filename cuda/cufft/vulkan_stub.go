//go:build vulkan

package cufft

// Placeholder for Vulkan builds: cuFFT is replaced by VkFFT (see the
// github.com/mumax/3/vulkan package, fftplan.go). Under `-tags vulkan` the
// cufft package compiles to an empty package; the demag/MFM convolution code
// in cuda/ has Vulkan-tagged equivalents instead.