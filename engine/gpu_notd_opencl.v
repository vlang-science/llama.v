module engine

fn new_opencl_projector(_ bool) !ProjectionDevice {
	return error('the OpenCL backend requires a build with -d opencl')
}
