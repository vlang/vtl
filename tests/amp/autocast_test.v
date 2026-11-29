module amp_test

import vtl.amp

fn test_eligible_operations_are_documented() ! {
	assert amp.eligible_ops() == ['matmul', 'conv2d', 'elementwise', 'reduction']
}

fn test_enabled_policy_selects_dtype_for_eligible_ops() ! {
	policy := amp.new_policy(true, .f32)!
	for operation in amp.eligible_ops() {
		assert policy.dtype_for(operation)! == .f32
	}
	wide := amp.new_policy(true, .f64)!
	assert wide.dtype_for('matmul')! == .f64
}

fn test_disabled_policy_selects_nothing() ! {
	policy := amp.new_policy(false, .f32)!
	policy.dtype_for('matmul') or {
		assert err.msg().contains('policy is disabled')
		return
	}
	assert false, 'disabled policy should not select a dtype'
}

fn test_unknown_operation_is_rejected() ! {
	policy := amp.new_policy(true, .f32)!
	policy.dtype_for('sort') or {
		assert err.msg().contains('no dtype rule')
		return
	}
	assert false, 'unknown operation should be rejected'
}

fn test_half_precision_is_explicitly_unsupported() ! {
	assert !amp.requires_half_support('f32')!
	assert !amp.requires_half_support('f64')!
	for name in ['f16', 'bfloat16'] {
		amp.requires_half_support(name) or {
			assert err.msg().contains('not supported by VTL')
			continue
		}
		assert false, '${name} should be rejected'
	}
}
