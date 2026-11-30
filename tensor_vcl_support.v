module vtl

// VclOperation names the tensor and neural-network operations that callers can
// request on an OpenCL/VCL device. This lives beside the VCL dispatch so the
// capability matrix cannot drift from the kernels that actually exist.
pub enum VclOperation {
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

// VclCapability records whether one operation/DType pair runs on-device.
pub struct VclCapability {
pub:
	operation VclOperation
	dtype     DType
	supported bool
	detail    string
}

// vcl_backend_available reports whether this build includes the VCL backend.
pub fn vcl_backend_available() bool {
	$if vcl ? {
		return true
	} $else {
		return false
	}
}

// vcl_capabilities is the operation/DType matrix for the OpenCL backend. It is
// intentionally small: transfer and add_scalar are the current kernel surface;
// compute and network dispatch remain unimplemented.
pub fn vcl_capabilities() []VclCapability {
	mut result := []VclCapability{}
	for dtype in [DType.float32, .float64] {
		result << VclCapability{
			operation: .add_scalar
			dtype:     dtype
			supported: true
			detail:    'VCL add_scalar smoke kernel'
		}
		for operation in [VclOperation.add, .multiply, .gemm, .gemv, .relu, .sigmoid, .linear_forward,
			.linear_backward] {
			result << VclCapability{
				operation: operation
				dtype:     dtype
				supported: false
				detail:    'CPU fallback; no VTL OpenCL kernel yet'
			}
		}
	}
	return result
}

// vcl_supported filters the matrix to operations that can run on-device.
pub fn vcl_supported() []VclCapability {
	return vcl_capabilities().filter(it.supported)
}

// vcl_is_supported answers the capability question for one operation/DType pair.
pub fn vcl_is_supported(operation VclOperation, dtype DType) bool {
	for capability in vcl_capabilities() {
		if capability.operation == operation && capability.dtype == dtype {
			return capability.supported
		}
	}
	return false
}

// vcl_ensure_supported turns an unsupported request into an explicit error
// rather than silently executing on the CPU while claiming device dispatch.
pub fn vcl_ensure_supported(operation VclOperation, dtype DType) ! {
	if !vcl_backend_available() {
		return error('vcl: backend is not compiled in; build with -d vcl')
	}
	if dtype != .float32 && dtype != .float64 {
		return error('vcl: dtype ${dtype} has no VCL tensor representation')
	}
	if !vcl_is_supported(operation, dtype) {
		return error('vcl: ${operation.str()} (${dtype}) has no VTL kernel; use the CPU path explicitly')
	}
}
