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
	mask := vtl.from_array([true, false, true], [3])!
	input.masked_sum(mask) or {
		assert err.msg().contains('does not broadcast')
		return
	}
	assert false, 'shape mismatch should be rejected'
}

fn test_masked_sum_broadcasts_mask() ! {
	c := ctx[f64]()
	input := c.variable(vtl.from_array([f64(1), 2, 3, 4, 5, 6], [2, 3])!, requires_grad: true)
	mask := vtl.from_array([false, true, false], [3])!
	result := input.masked_sum(mask)!
	assert result.value.get_nth[f64](0) == 14
	result.backprop()!
	assert input.grad.to_array() == [f64(1), 0, 1, 1, 0, 1]
}

fn test_masked_mean_forward_and_gradient() ! {
	c := ctx[f64]()
	input := c.variable(vtl.from_array([f64(1), 2, 3, 4], [2, 2])!, requires_grad: true)
	mask := vtl.from_array([false, true, false, true], [2, 2])!
	result := input.masked_mean(mask)!
	assert result.value.get_nth[f64](0) == 2.0
	result.backprop()!
	assert input.grad.to_array() == [f64(0.5), 0, 0.5, 0]
}

fn test_masked_mean_rejects_all_masked() ! {
	c := ctx[f64]()
	input := c.variable(vtl.from_array([f64(1), 2], [2])!, requires_grad: true)
	mask := vtl.from_array([true, true], [2])!
	input.masked_mean(mask) or {
		assert err.msg().contains('at least one value')
		return
	}
	assert false, 'all-masked mean should be rejected'
}

fn test_masked_mse_forward_and_gradient() ! {
	c := ctx[f64]()
	prediction := c.variable(vtl.from_array([f64(1), 2, 3], [3])!, requires_grad: true)
	target := c.variable(vtl.from_array([f64(2), 2, 5], [3])!, requires_grad: true)
	mask := vtl.from_array([false, true, false], [3])!
	loss := masked_mse(prediction, target, mask)!
	assert loss.value.get_nth[f64](0) == 2.5
	loss.backprop()!
	assert prediction.grad.to_array() == [f64(-1), 0, -2]
	assert target.grad.to_array() == [f64(1), 0, 2]
}

fn test_masked_mse_suppresses_non_finite_masked_values_and_gradients() ! {
	c := ctx[f64]()
	prediction := c.variable(vtl.from_array([f64(1), math.nan(), 3, math.inf(1)], [2, 2])!,
		requires_grad: true
	)
	target := c.variable(vtl.from_array([f64(2), math.inf(-1), 5, math.nan()], [2, 2])!,
		requires_grad: true
	)
	mask := vtl.from_array([false, true], [2])!
	mut loss := masked_mse(prediction, target, mask)!
	loss_val := loss.value.get_nth[f64](0)
	assert math.is_finite(loss_val)
	assert loss_val == 2.5
	loss.backprop()!
	for g in prediction.grad.to_array() {
		assert math.is_finite(g)
	}
	for g in target.grad.to_array() {
		assert math.is_finite(g)
	}
	assert prediction.grad.to_array() == [f64(-1), 0, -2, 0]
	assert target.grad.to_array() == [f64(1), 0, 2, 0]
}
