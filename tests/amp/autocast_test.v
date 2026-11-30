module amp_test

import vtl
import vtl.amp
import vtl.autograd

fn test_new_policy_uses_vtl_dtype() ! {
	policy := amp.new_policy(true, vtl.DType.float32)!
	assert policy.dtype == vtl.DType.float32
	assert policy.dtype_for('matmul')! == vtl.DType.float32
	wide := amp.new_policy(true, vtl.DType.float64)!
	assert wide.dtype_for('matmul')! == vtl.DType.float64
}

fn test_new_policy_rejects_unsupported_compute_dtype() ! {
	for dtype in [vtl.DType.boolean, vtl.DType.int32, vtl.DType.complex128, vtl.DType.string] {
		amp.new_policy(true, dtype) or {
			assert err.msg().contains('not a supported compute dtype')
			continue
		}
		assert false, '${dtype} must be rejected as a compute dtype'
	}
}

fn test_eligible_operations_are_documented() ! {
	assert amp.eligible_ops() == ['matmul', 'conv2d', 'elementwise', 'reduction']
}

fn test_disabled_policy_selects_nothing() ! {
	policy := amp.new_policy(false, vtl.DType.float32)!
	policy.dtype_for('matmul') or {
		assert err.msg().contains('policy is disabled')
		return
	}
	assert false, 'disabled policy should not select a dtype'
}

fn test_unknown_operation_is_rejected() ! {
	policy := amp.new_policy(true, vtl.DType.float32)!
	policy.dtype_for('sort') or {
		assert err.msg().contains('no dtype rule')
		return
	}
	assert false, 'unknown operation should be rejected'
}

fn test_policy_casts_real_tensor_to_compute_dtype() ! {
	input := vtl.from_array([f64(1), 2, 3], [3])!
	policy := amp.new_policy(true, vtl.DType.float32)!
	assert policy.should_cast(input)
	casted := policy.cast_f32(input)!
	assert casted.shape == [3]
	assert casted.dtype() == vtl.DType.float32
	assert casted.to_array() == [f32(1), 2, 3]

	disabled := amp.new_policy(false, vtl.DType.float32)!
	assert !disabled.should_cast(input)
}

fn test_policy_promotes_input_dtype_with_vtl_promote_types() ! {
	input := vtl.from_array([f64(1), 2], [2])!
	policy := amp.new_policy(true, vtl.DType.float32)!
	assert policy.compute_dtype_for(input)! == vtl.DType.float64
	wide := amp.new_policy(true, vtl.DType.float64)!
	assert wide.compute_dtype_for(input)! == vtl.DType.float64
}

fn test_policy_casts_autograd_variable() ! {
	c := autograd.ctx[f64]()
	variable := c.variable(vtl.from_array([f64(2), 3], [2])!, requires_grad: true)
	policy := amp.new_policy(true, vtl.DType.float32)!
	casted := policy.cast_variable_f32(variable)!
	assert casted.value.dtype() == vtl.DType.float32
	assert casted.value.to_array() == [f32(2), 3]
	assert casted.requires_grad
}

fn test_policy_runs_matmul_at_compute_dtype() ! {
	a := vtl.from_array([f64(1), 2, 3, 4], [2, 2])!
	b := vtl.from_array([f64(5), 6, 7, 8], [2, 2])!
	policy := amp.new_policy(true, vtl.DType.float32)!
	result := policy.matmul_f32(a, b)!
	assert result.dtype() == vtl.DType.float32
	assert result.shape == [2, 2]
	assert result.to_array() == [f32(19), 22, 43, 50]
}
