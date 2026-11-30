module tests

import os
import vtl

fn test_vcl_capability_matrix_is_complete() ! {
	all := vtl.vcl_capabilities()
	assert all.len == 18
	for dtype in [vtl.DType.float32, .float64] {
		for operation in [vtl.VclOperation.add_scalar, .add, .multiply, .gemm, .gemv, .relu, .sigmoid,
			.linear_forward, .linear_backward] {
			assert all.any(it.operation == operation && it.dtype == dtype)
		}
	}
}

fn test_vcl_only_add_scalar_is_supported() ! {
	supported := vtl.vcl_supported()
	assert supported.len == 2
	assert supported.all(it.operation == .add_scalar)
	assert vtl.vcl_is_supported(.add_scalar, vtl.DType.float32)
	assert vtl.vcl_is_supported(.add_scalar, vtl.DType.float64)
	assert !vtl.vcl_is_supported(.gemm, vtl.DType.float64)
	assert !vtl.vcl_is_supported(.linear_forward, vtl.DType.float32)
	assert !vtl.vcl_is_supported(.add_scalar, vtl.DType.int8)
}

fn test_vcl_ensure_supported_uses_backend_capability() ! {
	if !vtl.vcl_backend_available() {
		vtl.vcl_ensure_supported(.add_scalar, vtl.DType.float64) or {
			assert err.msg().contains('not compiled in')
			return
		}
		assert false, 'missing backend should be explicit'
	}

	vtl.vcl_ensure_supported(.add_scalar, vtl.DType.float64)!
	vtl.vcl_ensure_supported(.gemm, vtl.DType.float64) or {
		assert err.msg().contains('no VTL kernel')
		return
	}
	assert false, 'unimplemented gemm should be explicit'
}

fn test_vcl_ensure_supported_rejects_unknown_dtype() ! {
	if !vtl.vcl_backend_available() {
		return
	}
	vtl.vcl_ensure_supported(.add_scalar, vtl.DType.int8) or {
		assert err.msg().contains('no VCL tensor representation')
		return
	}
	assert false, 'unsupported dtype should be rejected'
}

fn test_opencl_matrix_is_documented_and_not_a_hollow_module() ! {
	root := os.join_path(os.dir(@FILE), '..')
	assert !os.exists(os.join_path(root, 'opencl', 'support.v')), 'top-level vtl.opencl module must not be reintroduced'

	doc_path := os.join_path(root, 'docs', 'OPENCL.md')
	assert os.exists(doc_path), 'OpenCL support matrix must live in docs/'
	doc := os.read_file(doc_path)!
	assert doc.contains('add_scalar')
	assert doc.contains('CPU fallback')
}
