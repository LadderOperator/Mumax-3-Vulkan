package cuda

// LogMemState prints the Vulkan memory pool's accounting with a descriptive
// label. It is a no-op unless MUMAX3_VK_MEMLOG is set. Used to trace VRAM
// retention across mesh resizes and demag allocation.
func LogMemState(label string) {
	if vkPool != nil {
		vkPool.LogState(label)
	}
}

// DrainMemFreeCache releases every buffer held in the Vulkan free-list cache,
// returning their device memory to the driver. Called on mesh resize: buffers
// cached at the old grid size will not be reused at the new size, so holding
// them only inflates peak VRAM at the moment the next size is loaded.
func DrainMemFreeCache() {
	if vkPool != nil {
		vkPool.DrainFreeCache()
	}
}
