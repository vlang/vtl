module autograd

import os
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

fn jacobian_square_test_function(x &Variable[f64]) !&Variable[f64] {
	return x.multiply(x)!
}

fn test_jacobian_preserves_multidimensional_shapes() ! {
	c := ctx[f64]()
	input := c.variable(vtl.from_array([f64(1), 2, 3, 4, 5, 6], [2, 3])!, requires_grad: false)

	result := jacobian[f64](jacobian_square_test_function, input)!
	assert result.shape == [2, 3, 2, 3]

	mut expected := []f64{len: 36, init: 0.0}
	for k in 0 .. 6 {
		expected[k * 6 + k] = 2 * (k + 1)
	}
	assert result.to_array() == expected
}

fn test_jacobian_handles_strided_input() ! {
	c := ctx[f64]()
	base := vtl.from_array([f64(1), 2, 3, 4, 5, 6], [2, 3])!
	strided := base.transpose([1, 0])!
	assert !strided.is_row_major_contiguous()
	input := c.variable(strided, requires_grad: false)

	result := jacobian[f64](jacobian_square_test_function, input)!
	assert result.shape == [3, 2, 3, 2]

	values := strided.to_array()
	mut expected := []f64{len: 36, init: 0.0}
	for k in 0 .. 6 {
		expected[k * 6 + k] = 2 * values[k]
	}
	assert result.to_array() == expected
}

fn test_jacobian_rejects_shape_changing_callback() ! {
	c := ctx[f64]()
	input := c.variable(vtl.from_array([f64(1), 2], [2])!, requires_grad: false)
	mut calls := 0
	f := fn [mut calls] (x &Variable[f64]) !&Variable[f64] {
		calls++
		squared := x.multiply(x)!
		if calls == 1 {
			return squared
		}
		return squared.reshape([1, 2])!
	}

	jacobian[f64](f, input) or {
		assert err.msg().contains('shape')
		return
	}
	assert false, 'shape-changing callback should be rejected'
}

fn test_jacobian_has_no_fixed_output_cap() ! {
	source := os.read_file(os.join_path(os.dir(@FILE), 'functional_jacobian.v'))!
	assert !source.contains('1_000_000'), 'jacobian must not cap the number of output elements'
	assert source.contains('1 .. output_size'), 'evaluation must continue for every output element'
}
