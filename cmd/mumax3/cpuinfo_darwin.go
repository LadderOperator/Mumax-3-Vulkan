//go:build darwin

package main

// macOS CPU / OS identification via sysctl, no cgo and no external process.

import (
	"fmt"
	"runtime"
	"strings"
	"syscall"
)

// sysctlString returns a string-valued sysctl, or "" when unavailable.
func sysctlString(name string) string {
	v, err := syscall.Sysctl(name)
	if err != nil {
		return ""
	}
	return strings.TrimSpace(v)
}

// getDarwinCPUInfo returns the CPU model and logical core count. On Apple
// Silicon machdep.cpu.brand_string is e.g. "Apple M4"; the Intel brand string
// already carries the clock, and Apple Silicon exposes no hw.cpufrequency.
func getDarwinCPUInfo() string {
	model := sysctlString("machdep.cpu.brand_string")
	if model == "" {
		model = sysctlString("hw.model")
	}
	if model == "" {
		model = "Unknown model"
	}
	return fmt.Sprintf("CPU info: %s, Cores: %d", model, runtime.NumCPU())
}

// getDarwinOSInfo returns the macOS product version and build, e.g.
// "macOS 26.6.2 (25G83)".
func getDarwinOSInfo() string {
	version := sysctlString("kern.osproductversion")
	build := sysctlString("kern.osversion")
	switch {
	case version != "" && build != "":
		return fmt.Sprintf("macOS %s (%s)", version, build)
	case version != "":
		return "macOS " + version
	default:
		return "macOS"
	}
}
