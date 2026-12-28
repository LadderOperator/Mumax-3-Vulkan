//go:build vulkan

package vulkan

import "strings"

// Device/workaround quirks database.
//
// Some Vulkan devices need a specific, named workaround to run correctly.
// Each workaround has its own name so enabling one for device A never turns on
// or off unrelated paths for device B. The policy switch is the environment
// variable
//
//	MUMAX3_VK_WA=auto|off|<name>[,<name>...]
//
//   - auto (default): enable the workarounds listed for this (goos, vendorID,
//     deviceID) in the quirk table below
//   - off: disable every workaround (the one-key reset when triaging whether
//     a new problem or an existing workaround causes it)
//   - explicit names: force-enable exactly these workarounds on any device,
//     for testing that the workaround has no side effects elsewhere
//
// The table lives in Go (not in shaders/shim) so that adding an entry does not
// touch the VkFFT side; the shim only receives a boolean per workaround.
const (
	// waFFTNswap forces VkFFT to use its paired X/Y workgroup remap for
	// axis-0 plans whose natural dispatch is 1xN (dispatch dimensions and
	// shader workgroup indices are both swapped).
	//
	// Needed on Radeon RX 550/550 Series under Windows: a 1xN compute
	// dispatch only executes its first workgroup there, so with the natural
	// dispatch only the first batch of rows gets transformed (demag kernel
	// FFT check reports a non-zero imaginary part). Observed on Windows
	// Vulkan 1.3.260; root cause on the driver side is not confirmed.
	waFFTNswap = "fft-nswap"
)

// quirkEntry maps one physical device (plus platform) to named workarounds.
type quirkEntry struct {
	GOOS        string // runtime.GOOS value; "" matches every platform
	VendorID    uint32 // Vulkan vendorID
	DeviceID    uint32 // Vulkan deviceID
	Workarounds []string
	Note        string
}

// quirkTable is the central list of known device-specific workarounds.
// Add new entries here (with a name, a symptom note and a platform scope).
var quirkTable = []quirkEntry{
	{
		GOOS:        "windows",
		VendorID:    0x1002, // AMD
		DeviceID:    0x699F, // Radeon RX 550/550 Series
		Workarounds: []string{waFFTNswap},
		Note: "1xN compute dispatch runs only the first workgroup (Windows Vulkan 1.3.260); " +
			"use VkFFT's X/Y workgroup remap",
	},
}

var knownQuirks = map[string]bool{
	waFFTNswap: true,
}

// resolvedQuirks is the outcome of applying MUMAX3_VK_WA for one device.
type resolvedQuirks struct {
	Enabled []string // named workarounds to apply
	Source  string   // "env" (forced via MUMAX3_VK_WA) or "table" (auto match) or ""
	Unknown []string // names in MUMAX3_VK_WA that are not in knownQuirks
}

// resolveQuirks turns the MUMAX3_VK_WA value into the workaround set for one
// (goos, vendorID, deviceID). Pure function so it can be unit tested without a
// Vulkan device.
func resolveQuirks(env, goos string, vendorID, deviceID uint32) resolvedQuirks {
	ev := strings.TrimSpace(env)
	switch {
	case ev == "" || strings.EqualFold(ev, "auto"):
		var out resolvedQuirks
		for _, e := range quirkTable {
			if e.GOOS != "" && !strings.EqualFold(e.GOOS, goos) {
				continue
			}
			if e.VendorID != vendorID || e.DeviceID != deviceID {
				continue
			}
			out.Enabled = append(out.Enabled, e.Workarounds...)
		}
		if len(out.Enabled) > 0 {
			out.Source = "table"
		}
		return out
	case strings.EqualFold(ev, "off"):
		return resolvedQuirks{}
	default:
		// Explicit comma-separated workaround names: force-enable on any
		// device/platform (testing and triage).
		out := resolvedQuirks{Source: "env"}
		seen := map[string]bool{}
		for _, raw := range strings.Split(ev, ",") {
			name := strings.ToLower(strings.TrimSpace(raw))
			if name == "" || seen[name] {
				continue
			}
			seen[name] = true
			if !knownQuirks[name] {
				out.Unknown = append(out.Unknown, name)
				continue
			}
			out.Enabled = append(out.Enabled, name)
		}
		if len(out.Enabled) == 0 {
			out.Source = ""
		}
		return out
	}
}

// hasQuirk reports whether name is in the resolved workaround list.
func hasQuirk(enabled []string, name string) bool {
	for _, n := range enabled {
		if n == name {
			return true
		}
	}
	return false
}
