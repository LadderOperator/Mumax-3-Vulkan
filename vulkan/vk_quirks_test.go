//go:build vulkan

package vulkan

import (
	"reflect"
	"testing"
)

func TestResolveQuirksTableMatch(t *testing.T) {
	r := resolveQuirks("", "windows", 0x1002, 0x699F)
	if r.Source != "table" || !reflect.DeepEqual(r.Enabled, []string{waFFTNswap}) {
		t.Fatalf("windows RX550 auto: got %+v, want table + [fft-nswap]", r)
	}

	// Same device on another platform must not auto-enable the workaround.
	r = resolveQuirks("auto", "linux", 0x1002, 0x699F)
	if len(r.Enabled) != 0 || r.Source != "" {
		t.Fatalf("linux RX550 auto: got %+v, want none", r)
	}

	// Other devices are not matched by auto.
	r = resolveQuirks("auto", "windows", 0x1002, 0x1234)
	if len(r.Enabled) != 0 || r.Source != "" {
		t.Fatalf("unknown device auto: got %+v, want none", r)
	}
	r = resolveQuirks("auto", "windows", 0x8086, 0x699F)
	if len(r.Enabled) != 0 {
		t.Fatalf("different vendor auto: got %+v, want none", r)
	}
}

func TestResolveQuirksOff(t *testing.T) {
	for _, v := range []string{"off", "OFF", " off "} {
		r := resolveQuirks(v, "windows", 0x1002, 0x699F)
		if len(r.Enabled) != 0 || r.Source != "" {
			t.Fatalf("MUMAX3_VK_WA=%q on RX550: got %+v, want none", v, r)
		}
	}
}

func TestResolveQuirksExplicitList(t *testing.T) {
	// Forced name applies even on a non-matching platform/device.
	r := resolveQuirks("fft-nswap", "linux", 0x8086, 0x0001)
	if r.Source != "env" || !reflect.DeepEqual(r.Enabled, []string{waFFTNswap}) {
		t.Fatalf("forced fft-nswap: got %+v", r)
	}

	// Whitespace, case and duplicates are tolerated.
	r = resolveQuirks(" FFT-NSWAP , fft-nswap ", "windows", 0x1002, 0x699F)
	if !reflect.DeepEqual(r.Enabled, []string{waFFTNswap}) || len(r.Unknown) != 0 {
		t.Fatalf("normalised list: got %+v", r)
	}

	// Unknown names are reported and ignored, known ones still apply.
	r = resolveQuirks("bogus,fft-nswap", "windows", 0x1002, 0x699F)
	if !reflect.DeepEqual(r.Enabled, []string{waFFTNswap}) {
		t.Fatalf("mixed list enabled: got %+v", r)
	}
	if !reflect.DeepEqual(r.Unknown, []string{"bogus"}) {
		t.Fatalf("mixed list unknown: got %+v", r)
	}

	// Only unknown names: nothing enabled, source cleared.
	r = resolveQuirks("nope", "windows", 0x1002, 0x699F)
	if len(r.Enabled) != 0 || r.Source != "" || !reflect.DeepEqual(r.Unknown, []string{"nope"}) {
		t.Fatalf("only unknown: got %+v", r)
	}

	// Empty entries are skipped.
	r = resolveQuirks(",fft-nswap,,", "windows", 0x1002, 0x699F)
	if !reflect.DeepEqual(r.Enabled, []string{waFFTNswap}) {
		t.Fatalf("empty entries: got %+v", r)
	}
}

func TestHasQuirk(t *testing.T) {
	if !hasQuirk([]string{waFFTNswap}, waFFTNswap) {
		t.Fatal("hasQuirk missed present name")
	}
	if hasQuirk(nil, waFFTNswap) || hasQuirk([]string{"other"}, waFFTNswap) {
		t.Fatal("hasQuirk found absent name")
	}
}
