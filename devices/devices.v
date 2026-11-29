module devices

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
// `cuda:0`-style strings.
pub struct DeviceRef {
pub:
	device   Device
	index    int
	explicit bool
}

// cpu returns the always-available CPU device.
pub fn cpu() DeviceRef {
	return DeviceRef{ device: .cpu, index: 0 }
}

// parse decodes a device string such as `cpu`, `cuda`, or `vulkan:1`.
pub fn parse(text string) !DeviceRef {
	if text.len == 0 {
		return error('devices: empty device string')
	}
	mut name := text
	mut index := 0
	mut explicit := false
	if colon := text.index(':') {
		name = text[..colon]
		explicit = true
		index = strconv.atoi(text[colon + 1..]) or {
			return error('devices: invalid device index in ${text}')
		}
		if index < 0 {
			return error('devices: device index must be non-negative')
		}
	}
	mut device := Device.cpu
	match name {
		'cpu' { device = .cpu }
		'cuda' { device = .cuda }
		'vulkan' { device = .vulkan }
		'opencl' { device = .opencl }
		else { return error('devices: unknown device ${name}') }
	}
	if device == .cpu && explicit {
		return error('devices: cpu does not take a device index')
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

// compiled reports whether this build includes support for the device family.
// CPU is always available; accelerators are opt-in build flags.
pub fn (d &DeviceRef) compiled() bool {
	return match d.device {
		.cpu { true }
		.cuda {
			$if cuda ? {
				true
			} $else {
				false
			}
		}
		.vulkan {
			$if vulkan ? {
				true
			} $else {
				false
			}
		}
		.opencl {
			$if opencl ? {
				true
			} $else {
				false
			}
		}
	}
}

// ensure_available rejects references to backends that are not compiled in.
// It is a capability check only; hardware availability must still be probed by
// the backend itself.
pub fn (d &DeviceRef) ensure_available() ! {
	if !d.compiled() {
		return error('devices: ${d.name()} is not available in this build')
	}
}

// candidates lists all supported device families for capability discovery.
pub fn candidates() []DeviceRef {
	return [cpu(), DeviceRef{ device: .cuda, index: 0 }, DeviceRef{ device: .vulkan, index: 0 },
		DeviceRef{ device: .opencl, index: 0 }]
}
