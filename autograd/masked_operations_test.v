module autograd

import math
import vtl

fn test_masked_sum_forward_and_gradient() ! {
	c := ctx[f64]()
	input := c.variable(vtl.from_array([f64(1), 2, 3, 4], [2, 2])!, requires_grad: true)
	mask := vtl.from_array([false, true, false, true], [2, 2])!

	result := input.masked_sum(mask)!
	assert result.value.get_nth[f64](0) == 4
	result.backprop()!
	assert input.grad.to_array() == [f64(1), 0, 1, 0]
	assert input.value.to_array() == [f64(1), 2, 3, 4]
}

fn test_masked_sum_all_masked_yields_zero_gradient() ! {
	c := ctx[f64]()
	input := c.variable(vtl.from_array([f64(3), 5], [2])!, requires_grad: true)
	mask := vtl.from_array([true, true], [2])!

	result := input.masked_sum(mask)!
	assert result.value.get_nth[f64](0) == 0
	result.backprop()!
	assert input.grad.to_array() == [f64(0), 0]
}

fn test_masked_sum_suppresses_non_finite_payloads() ! {
	c := ctx[f64]()
	input := c.variable(vtl.from_array([f64(2), math.nan()], [2])!, requires_grad: true)
	mask := vtl.from_array([false, true], [2])!

	result := input.masked_sum(mask)!
	assert result.value.get_nth[f64](0) == 2
	result.backprop()!
	assert input.grad.to_array() == [f64(1), 0]
}

fn test_masked_sum_rejects_shape_mismatch() ! {
	c := ctx[f64]()
	input := c.variable(vtl.from_array([f64(1), 2], [2])!, requires_grad: true)
	mask := vtl.from_array([true], [1])!
	input.masked_sum(mask) or {
		assert err.msg().contains('does not match value shape')
		return
	}
	assert false, 'shape mismatch should be rejected'
}
