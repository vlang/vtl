module vtl

import vsl.cuda

fn runtime_cuda_device_count() !int {
	return cuda.get_device_count()!
}
