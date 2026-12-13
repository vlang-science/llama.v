module engine

fn new_vulkan_projector() !ProjectionDevice {
	return error('the Vulkan backend requires a build with -d vulkan')
}
