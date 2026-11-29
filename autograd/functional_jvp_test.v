module autograd

import vtl

fn test_jvp_contracts_jacobian_with_tangent() ! {
	c := ctx[f64]()
	input := c.variable(vtl.from_array([f64(2), 3], [2])!, requires_grad: false)
	tangent := vtl.from_array([f64(1), 2], [2])!

	result := jvp[f64](fn (x &Variable[f64]) !&Variable[f64] {
		squared := x.multiply(x)!
		three := x.context.variable(vtl.from_array([f64(3)], [1])!, requires_grad: false)
		scaled := x.multiply(three)!
		return concatenate[f64]([squared, scaled], vtl.AxisData{ axis: 0 })
	}, input, tangent)!

	assert result.shape == [4]
	assert result.to_array() == [f64(4), 12, 3, 6]
}

fn test_jvp_rejects_tangent_size_mismatch() ! {
	c := ctx[f64]()
	input := c.variable(vtl.from_array([f64(2), 3], [2])!, requires_grad: false)
	tangent := vtl.from_array([f64(1)], [1])!
	jvp[f64](fn (x &Variable[f64]) !&Variable[f64] {
		return x.sum()!
	}, input, tangent) or {
		assert err.msg().contains('does not match input size')
		return
	}
	assert false, 'tangent size mismatch should be rejected'
}

fn test_jvp_rejects_empty_input() ! {
	c := ctx[f64]()
	input := c.variable(vtl.from_array([]f64{}, [0])!, requires_grad: false)
	tangent := vtl.from_array([]f64{}, [0])!
	jvp[f64](fn (x &Variable[f64]) !&Variable[f64] {
		return x.sum()!
	}, input, tangent) or {
		assert err.msg().contains('at least one element')
		return
	}
	assert false, 'empty input should be rejected'
}
