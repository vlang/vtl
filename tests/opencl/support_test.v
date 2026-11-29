module opencl_test

import vtl.opencl

fn test_capability_matrix_is_complete() ! {
	all := opencl.capabilities()
	assert all.len == 18
	for dtype in ['f32', 'f64'] {
		for operation in [opencl.Operation.add_scalar, .add, .multiply, .gemm, .gemv, .relu, .sigmoid,
			.linear_forward, .linear_backward] {
			assert all.any(it.operation == operation && it.dtype == dtype)
		}
	}
}

fn test_only_add_scalar_is_supported() ! {
	supported := opencl.supported()
	assert supported.len == 2
	assert supported.all(it.operation == .add_scalar)
	assert opencl.is_supported(.add_scalar, 'f32')
	assert opencl.is_supported(.add_scalar, 'f64')
	assert !opencl.is_supported(.gemm, 'f64')
	assert !opencl.is_supported(.linear_forward, 'f32')
}

fn test_ensure_supported_uses_backend_capability() ! {
	if !opencl.backend_available() {
		opencl.ensure_supported(.add_scalar, 'f64') or {
			assert err.msg().contains('not compiled in')
			return
		}
		assert false, 'missing backend should be explicit'
	}

	opencl.ensure_supported(.add_scalar, 'f64')!
	opencl.ensure_supported(.gemm, 'f64') or {
		assert err.msg().contains('no VTL kernel')
		return
	}
	assert false, 'unimplemented gemm should be explicit'
}

fn test_ensure_supported_rejects_unknown_dtype() ! {
	if !opencl.backend_available() {
		return
	}
	opencl.ensure_supported(.add_scalar, 'i8') or {
		assert err.msg().contains('no VCL tensor representation')
		return
	}
	assert false, 'unsupported dtype should be rejected'
}
