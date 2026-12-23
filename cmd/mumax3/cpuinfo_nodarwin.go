//go:build !darwin

package main

// getDarwinCPUInfo / getDarwinOSInfo are implemented for macOS in
// cpuinfo_darwin.go. These stubs keep the shared dispatch in main.go compiling
// on other platforms; they are never called there.
func getDarwinCPUInfo() string { return "CPU info: Unknown (non-macOS build)" }
func getDarwinOSInfo() string  { return "macOS" }
