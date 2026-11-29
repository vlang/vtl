module opencl

// Operation names the tensor and neural-network operations that can be
// requested on an OpenCL/VCL device. Only the subset with a real VTL kernel is
// marked supported; everything else must fall back explicitly.
pub enum Operation {
	add_scalar
	add
	multiply
	gemm
	gemv
	relu
	sigmoid
	linear_forward
	linear_backward
}

// Capability records whether one operation/dtype pair runs on-device.
pub struct Capability {
pub:
	operation Operation
	dtype     string
	supported bool
	detail    string
}

// backend_available reports whether this build includes the VCL backend.
pub fn backend_available() bool {
	$if vcl ? {
		return true
	} $else {
		return false
	}
}

// capabilities is the supported-operation matrix for the OpenCL backend.
// It is intentionally small: transfers and add_scalar are the current kernel
// surface; compute and network dispatch remain unimplemented.
pub fn capabilities() []Capability {
	mut result := []Capability{}
	for dtype in ['f32', 'f64'] {
		result << Capability{
			operation: .add_scalar
			dtype:     dtype
			supported: true
			detail:    'VCL add_scalar smoke kernel'
		}
		for operation in [Operation.add, .multiply, .gemm, .gemv, .relu, .sigmoid, .linear_forward,
			.linear_backward] {
			result << Capability{
				operation: operation
				dtype:     dtype
				supported: false
				detail:    'CPU fallback; no VTL OpenCL kernel yet'
			}
		}
	}
	return result
}

// supported lists the operation/dtype pairs that can run on OpenCL.
pub fn supported() []Capability {
	return capabilities().filter(it.supported)
}

// is_supported answers the capability question for one pair.
pub fn is_supported(operation Operation, dtype string) bool {
	for capability in capabilities() {
		if capability.operation == operation && capability.dtype == dtype {
			return capability.supported
		}
	}
	return false
}

// ensure_supported turns an unsupported request into an explicit error rather
// than silently executing on the CPU while claiming device dispatch.
pub fn ensure_supported(operation Operation, dtype string) ! {
	if !backend_available() {
		return error('opencl: VCL backend is not compiled in; build with -d vcl')
	}
	if dtype !in ['f32', 'f64'] {
		return error('opencl: dtype ${dtype} has no VCL tensor representation')
	}
	if !is_supported(operation, dtype) {
		return error('opencl: ${operation.str()} (${dtype}) has no VTL kernel; use the CPU path explicitly')
	}
}
