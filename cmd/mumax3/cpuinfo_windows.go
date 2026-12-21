//go:build windows

package main

// Windows CPU identification without wmic (which Windows 11 24H2 and later
// no longer ship): the firmware CPU description is read straight from the
// registry, so no external process is spawned at startup.

import (
	"fmt"
	"runtime"
	"strings"
	"syscall"
	"unicode/utf16"
	"unsafe"
)

const (
	cpuBaseKey = `HARDWARE\DESCRIPTION\System\CentralProcessor\0`
	keyRead    = 0x20019 // KEY_READ
	regSz      = 1
	regDword   = 4
)

// regQueryString reads a REG_SZ value under HKLM.
func regQueryString(subKey, value string) (string, bool) {
	var h syscall.Handle
	if err := syscall.RegOpenKeyEx(syscall.HKEY_LOCAL_MACHINE, syscall.StringToUTF16Ptr(subKey), 0, keyRead, &h); err != nil {
		return "", false
	}
	defer syscall.RegCloseKey(h)

	name := syscall.StringToUTF16Ptr(value)
	var typ, n uint32
	if err := syscall.RegQueryValueEx(h, name, nil, &typ, nil, &n); err != nil || typ != regSz || n < 2 {
		return "", false
	}
	buf := make([]byte, n)
	if err := syscall.RegQueryValueEx(h, name, nil, &typ, &buf[0], &n); err != nil {
		return "", false
	}
	// The buffer holds UTF-16LE data, possibly NUL-terminated.
	u16 := make([]uint16, 0, len(buf)/2)
	for i := 0; i+1 < len(buf); i += 2 {
		c := uint16(buf[i]) | uint16(buf[i+1])<<8
		if c == 0 {
			break
		}
		u16 = append(u16, c)
	}
	s := strings.TrimRight(string(utf16.Decode(u16)), "\x00")
	return s, s != ""
}

// regGetDword reads a REG_DWORD value under HKLM.
func regGetDword(subKey, value string) (uint32, bool) {
	var h syscall.Handle
	if err := syscall.RegOpenKeyEx(syscall.HKEY_LOCAL_MACHINE, syscall.StringToUTF16Ptr(subKey), 0, keyRead, &h); err != nil {
		return 0, false
	}
	defer syscall.RegCloseKey(h)

	var typ uint32
	var data uint32
	n := uint32(unsafe.Sizeof(data))
	if err := syscall.RegQueryValueEx(h, syscall.StringToUTF16Ptr(value), nil, &typ, (*byte)(unsafe.Pointer(&data)), &n); err != nil || typ != regDword {
		return 0, false
	}
	return data, true
}

// getWindowsCPUInfo returns the CPU model, logical core count and nominal
// clock frequency, read from the registry (no wmic, no PowerShell).
func getWindowsCPUInfo() string {
	model, ok := regQueryString(cpuBaseKey, "ProcessorNameString")
	if !ok {
		model = "Unknown model"
	}
	clock := "Unknown clock frequency"
	if mhz, ok := regGetDword(cpuBaseKey, "~MHz"); ok {
		clock = fmt.Sprintf("%d MHz", mhz)
	}
	return fmt.Sprintf("CPU info: %s, Cores: %d, %s", model, runtime.NumCPU(), clock)
}