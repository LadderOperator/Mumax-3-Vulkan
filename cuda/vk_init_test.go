//go:build vulkan

package cuda

// Vulkan counterpart of init_test.go: needed for all other tests.
// Init is idempotent, so tests that call it again are unaffected.
func init() {
	Init(0)
}
