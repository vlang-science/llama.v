module engine

fn new_cuda_projector() !ProjectionDevice {
	return error('the CUDA backend requires a build with -d cuda_driver')
}
