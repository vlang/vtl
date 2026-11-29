module autograd

import vtl

fn test_zero_grad_resets_accumulated_gradient() ! {
	c := ctx[f64]()
	mut input := c.variable(vtl.from_array([f64(2), 3], [2])!, requires_grad: true)
	mut output := input.multiply(input)!
	mut loss := output.sum()!
	loss.backprop()!
	assert input.grad.to_array().any(it != 0)

	input.zero_grad()
	assert input.grad.to_array() == [f64(0), 0]
}

fn test_clear_graph_frees_nodes_without_backprop() ! {
	mut c := ctx[f64]()
	input := c.variable(vtl.from_array([f64(2)], [1])!, requires_grad: true)
	_ = input.multiply(input)!
	assert c.graph_len() > 0

	c.clear_graph()
	assert c.graph_len() == 0

	later := input.add(input)!
	assert later.value.to_array() == [f64(4)]
}

fn test_with_grad_restores_previous_setting() ! {
	mut c := ctx[f64]()
	assert !c.no_grad
	input := c.variable(vtl.from_array([f64(2)], [1])!, requires_grad: true)

	tracked := with_grad[f64, bool](mut c, false, fn [input] () !bool {
		result := input.multiply(input)!
		return result.requires_grad
	})!
	assert !tracked
	assert !c.no_grad

	untracked := with_grad[f64, bool](mut c, true, fn [input] () !bool {
		result := input.multiply(input)!
		return result.requires_grad
	})!
	assert untracked
	assert !c.no_grad
}

fn test_with_grad_restores_setting_after_error() ! {
	mut c := ctx[f64]()
	with_grad[f64, int](mut c, false, fn () !int {
		return error('boom')
	}) or {
		assert err.msg().contains('boom')
		assert !c.no_grad
		return
	}
	assert false, 'callback error should propagate'
}
