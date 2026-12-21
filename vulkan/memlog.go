package vulkan

import (
	"fmt"
	"log"
	"os"
	"strconv"
)

// Memory accounting log, enabled with MUMAX3_VK_MEMLOG=1 (or true/yes). When
// on, the Vulkan backend prints pool usage, free-cache size, large
// allocations, and per-buffer memory-type/heap choices to stderr, so VRAM
// retention across mesh resizes and demag allocation can be traced. Off by
// default: the guards are cheap but the output is verbose.
var memLogEnabled = parseMemLogFlag(os.Getenv("MUMAX3_VK_MEMLOG"))

func parseMemLogFlag(v string) bool {
	if v == "" {
		return false
	}
	if b, err := strconv.ParseBool(v); err == nil {
		return b
	}
	return true // any other non-empty value enables logging
}

var memLog = log.New(os.Stderr, "[memlog] ", 0)

// memLogAllocThreshold is the minimum allocation size MemPool.Alloc logs;
// smaller allocations are too numerous to be useful.
const memLogAllocThreshold = 1 << 20 // 1 MiB

// MemLogEnabled reports whether memory logging is active.
func MemLogEnabled() bool { return memLogEnabled }

// LogMem prints a memory-logging line. No-op unless MUMAX3_VK_MEMLOG is set.
func LogMem(format string, args ...interface{}) {
	if memLogEnabled {
		memLog.Printf(format, args...)
	}
}

// humanBytes formats a byte count as a short human-readable string.
func humanBytes(n uint64) string {
	units := []string{"B", "KiB", "MiB", "GiB", "TiB"}
	v := float64(n)
	i := 0
	for v >= 1024 && i < len(units)-1 {
		v /= 1024
		i++
	}
	if i == 0 {
		return fmt.Sprintf("%dB", n)
	}
	return fmt.Sprintf("%.2f%s", v, units[i])
}
