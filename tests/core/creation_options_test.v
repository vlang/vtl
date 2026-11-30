module core

import vtl

fn test_creation_options_accept_only_cpu() ! {
	vtl.zeros_on[f64]([2], device: 'cpu')!
	vtl.zeros_on[f64]([2], device: 'vulkan:0') or {
		assert err.msg().contains('not available for tensor creation'), 'unexpected error: ${err.msg()}'
		return
	}
	assert false, 'accelerator device should be rejected'
}

fn test_creation_options_validate_shape() ! {
	vtl.validate_creation_shape[f64]([])!
	vtl.validate_creation_shape[f64]([0, 3])!
	vtl.validate_creation_shape[f64]([-1, 2]) or {
		assert err.msg().contains('non-negative'), 'unexpected error: ${err.msg()}'
		return
	}
	assert false, 'negative dimension should be rejected'
}

fn test_creation_options_reject_shape_overflow() ! {
	vtl.zeros_on[f64]([2_000_000_000, 2_000_000_000]) or {
		assert err.msg().contains('overflow'), 'unexpected error: ${err.msg()}'
		return
	}
	assert false, 'overflowing shape should be rejected'
}

fn test_creation_options_reject_element_count_overflow() ! {
	vtl.zeros_on[u8]([max_int, 2]) or {
		assert err.msg().contains('product overflows'), 'unexpected error: ${err.msg()}'
		return
	}
	assert false, 'overflowing element count should be rejected'
}

fn test_creation_helpers_preserve_values_and_memory_format() ! {
	zeros := vtl.zeros_on[f64]([2, 2], memory: .col_major)!
	assert zeros.memory == .col_major
	assert zeros.strides == [1, 2]
	assert zeros.to_array() == [f64(0), 0, 0, 0]

	ones := vtl.ones_on[f64]([2, 2], memory: .col_major)!
	assert ones.memory == .col_major
	assert ones.strides == [1, 2]
	assert ones.to_array() == [f64(1), 1, 1, 1]

	full := vtl.full_on[f64]([3], 0.5, memory: .col_major)!
	assert full.memory == .col_major
	assert full.strides == [1]
	assert full.to_array() == [f64(0.5), 0.5, 0.5]
}
