module vtl

fn runtime_cuda_device_count() !int {
	return error('vtl: CUDA support is not compiled in')
}
