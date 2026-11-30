module vtl

import vsl.vcl

fn runtime_opencl_device_count() !int {
	devices := vcl.get_devices(.all)!
	if devices.len == 0 {
		return error('vtl: no OpenCL devices found')
	}
	return devices.len
}
