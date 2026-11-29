module autograd

import vtl

fn jacobian_test_function(x &Variable[f64]) !&Variable[f64] {
	first := x.multiply(x)!
	three := x.context.variable(vtl.from_array([f64(3)], [1])!, requires_grad: false)
	second := x.multiply(three)!
	return concatenate[f64]([first, second], vtl.AxisData{ axis: 0 })
}

fn test_jacobian_matches_analytic_gradients() ! {
	c := ctx[f64]()
	input := c.variable(vtl.from_array([f64(2), 3], [2])!, requires_grad: false)

	result := jacobian[f64](jacobian_test_function, input)!
	assert result.shape == [4, 2]
	assert result.to_array() == [f64(4), 0, 0, 6, 3, 0, 0, 3]
}

fn test_jacobian_rejects_empty_input() ! {
	c := ctx[f64]()
	input := c.variable(vtl.from_array([]f64{}, [0])!, requires_grad: false)
	jacobian[f64](jacobian_test_function, input) or {
		assert err.msg().contains('at least one element')
		return
	}
	assert false, 'empty input should be rejected'
}

fn test_jacobian_works_with_scalar_output() ! {
	c := ctx[f64]()
	input := c.variable(vtl.from_array([f64(1), 2], [2])!, requires_grad: false)
	result := jacobian[f64](fn (x &Variable[f64]) !&Variable[f64] {
		return x.sum()!
	}, input)!
	assert result.shape == [1, 2]
	assert result.to_array() == [f64(1), 1]
}
