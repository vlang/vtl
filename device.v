module vtl

import strconv

// Device is the backend family used by VTL's device model. It is independent
// of tensor element type: dtype selection stays a generic type argument.
pub enum Device {
	cpu
	cuda
	vulkan
	opencl
}

// DeviceRef names a device family and an optional ordinal, matching PyTorch's
// `cuda:0`-style strings. Fields are private so every instance has been
// validated by parse_device; use the accessors to inspect one.
pub struct DeviceRef {
	device   Device
	index    int
	explicit bool
}

// family returns the backend family of the reference.
pub fn (d &DeviceRef) family() Device {
	return d.device
}

// ordinal returns the device index (always 0 for CPU).
pub fn (d &DeviceRef) ordinal() int {
	return d.index
}

// has_explicit_ordinal reports whether the index was written in the source
// string, which `name()` preserves.
pub fn (d &DeviceRef) has_explicit_ordinal() bool {
	return d.explicit
}

// cpu_device returns the always-available CPU device.
pub fn cpu_device() DeviceRef {
	return DeviceRef{ device: .cpu, index: 0 }
}

// parse_device decodes a device string such as `cpu`, `cuda`, or `vulkan:1`.
pub fn parse_device(text string) !DeviceRef {
	if text.len == 0 {
		return error('vtl: empty device string')
	}
	mut name := text
	mut index := 0
	mut explicit := false
	if colon := text.index(':') {
		name = text[..colon]
		explicit = true
		index = strconv.atoi(text[colon + 1..]) or {
			return error('vtl: invalid device index in ${text}')
		}
		if index < 0 {
			return error('vtl: device index must be non-negative')
		}
	}
	mut device := Device.cpu
	match name {
		'cpu' { device = .cpu }
		'cuda' { device = .cuda }
		'vulkan' { device = .vulkan }
		'opencl' { device = .opencl }
		else { return error('vtl: unknown device ${name}') }
	}
	if device == .cpu && explicit {
		return error('vtl: cpu does not take a device index')
	}
	return DeviceRef{ device: device, index: index, explicit: explicit }
}

// name renders the device as a canonical string.
pub fn (d &DeviceRef) name() string {
	if d.device == .cpu {
		return 'cpu'
	}
	if d.explicit {
		return '${d.device.str()}:${d.index}'
	}
	return d.device.str()
}

// is_accelerator reports whether the reference names a non-CPU backend.
pub fn (d &DeviceRef) is_accelerator() bool {
	return d.device != .cpu
}

// compiled_with is the build-capability policy for a device family, given the
// active compile-time flags. It is split out from compiled() so the policy can
// be tested without building each accelerator backend.
pub fn compiled_with(device Device, flags []string) bool {
	return match device {
		.cpu { true }
		// These are the same flags that select Tensor.cuda/vulkan/vcl transfer
		// paths (tensor_*_d_<flag>.v). OpenCL/VCL is NOT enabled by `opencl`.
		.cuda { 'cuda' in flags }
		.vulkan { 'vulkan' in flags }
		.opencl { 'vcl' in flags }
	}
}

fn build_flags() []string {
	mut flags := []string{}
	$if cuda ? {
		flags << 'cuda'
	}
	$if vulkan ? {
		flags << 'vulkan'
	}
	$if vcl ? {
		flags << 'vcl'
	}
	return flags
}

// compiled reports whether this build includes support for the device family.
pub fn (d &DeviceRef) compiled() bool {
	return compiled_with(d.device, build_flags())
}

// device_count probes the runtime for the number of addressable devices of a
// family. CPU has one; CUDA and OpenCL/VCL ask their backend. Vulkan exposes a
// single default device in vsl.vulkan (no ordinal selection), so only ordinal
// zero is valid there.
pub fn device_count(device Device) !int {
	return match device {
		.cpu { 1 }
		.cuda { runtime_cuda_device_count()! }
		.vulkan { 1 }
		.opencl { runtime_opencl_device_count()! }
	}
}

// ensure_ordinal checks an ordinal against a runtime device count. It is the
// part of ensure_available that does not require a live backend, and is useful
// when a caller already knows how many devices are available.
pub fn (d &DeviceRef) ensure_ordinal(available int) ! {
	if d.index >= available {
		return error('vtl: ${d.name()} ordinal ${d.index} is out of range (${available} available)')
	}
}

// ensure_available rejects references to backends that are not compiled in or
// whose ordinal exceeds the number of devices the runtime reports. Hardware
// availability is still probed by the backend itself.
pub fn (d &DeviceRef) ensure_available() ! {
	if !d.compiled() {
		return error('vtl: ${d.name()} is not available in this build')
	}
	d.ensure_ordinal(device_count(d.device)!)!
}

// device_candidates lists all supported device families for discovery.
pub fn device_candidates() []DeviceRef {
	return [cpu_device(), DeviceRef{ device: .cuda, index: 0 }, DeviceRef{ device: .vulkan, index: 0 },
		DeviceRef{ device: .opencl, index: 0 }]
}
