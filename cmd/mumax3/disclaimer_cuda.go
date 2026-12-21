//go:build !vulkan

package main

// portDisclaimer is empty in the CUDA build; the Vulkan fork prints its own
// disclaimer (see disclaimer_vulkan.go).
var portDisclaimer []string