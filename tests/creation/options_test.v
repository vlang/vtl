module creation_test

import vtl.creation

fn test_contracts_document_cpu_only_creation() ! {
	all := creation.contracts()
	assert all.len == 6
	for contract in all {
		assert contract.device == 'cpu'
		assert contract.detail.contains('generic type argument')
	}
}

fn test_validate_device_accepts_only_cpu() ! {
	creation.validate_device('cpu')!
	creation.validate_device('cuda:0') or {
		assert err.msg().contains('not available for tensor creation')
		return
	}
	assert false, 'accelerator device should be rejected'
}

fn test_validate_shape_allows_empty_and_scalar() ! {
	creation.validate_shape([])!
	creation.validate_shape([0, 3])!
	creation.validate_shape([-1, 2]) or {
		assert err.msg().contains('non-negative')
		return
	}
	assert false, 'negative dimension should be rejected'
}

fn test_creation_helpers_produce_expected_values() ! {
	zeros := creation.zeros_on[f64]([2, 2], 'cpu')!
	assert zeros.to_array() == [f64(0), 0, 0, 0]

	ones := creation.ones_on[f64]([2, 2], 'cpu')!
	assert ones.to_array() == [f64(1), 1, 1, 1]

	full := creation.full_on[f64]([3], 0.5, 'cpu')!
	assert full.to_array() == [f64(0.5), 0.5, 0.5]
}

fn test_creation_helpers_reject_bad_options() ! {
	creation.zeros_on[f64]([2], 'vulkan:0') or {
		assert err.msg().contains('not available for tensor creation')
		return
	}
	assert false, 'unavailable device should be rejected'
}

fn test_creation_helpers_validate_shape() ! {
	creation.ones_on[f64]([-1], 'cpu') or {
		assert err.msg().contains('non-negative')
		return
	}
	assert false, 'negative dimension should be rejected'
}
