//go:build !windows

package main

// getWindowsCPUInfo is implemented for Windows in cpuinfo_windows.go
// (registry-based). This stub only exists so the shared dispatch in
// getCPUInfo() compiles on other platforms.
func getWindowsCPUInfo() string {
	return "CPU info: Unknown (non-Windows build)"
}