module autograd

import vtl
import os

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

fn test_jvp_preserves_scalar_output_shape() ! {
	c := ctx[f64]()
	input := c.variable(vtl.from_array([f64(2), 3], [2])!, requires_grad: false)
	tangent := vtl.from_array([f64(1), 2], [2])!

	result := jvp[f64](fn (x &Variable[f64]) !&Variable[f64] {
		return x.sum()!.reshape([])!
	}, input, tangent)!

	assert result.shape == [], 'scalar output shape must be preserved, got ${result.shape}'
	assert result.to_array() == [f64(3)]
}

fn test_jvp_preserves_rank2_output_shape() ! {
	c := ctx[f64]()
	input := c.variable(vtl.from_array([f64(2), 3], [2])!, requires_grad: false)
	tangent := vtl.from_array([f64(1), 2], [2])!

	result := jvp[f64](fn (x &Variable[f64]) !&Variable[f64] {
		return x.multiply(x)!.reshape([1, 2])!
	}, input, tangent)!

	assert result.shape == [1, 2], 'rank-2 output shape must be preserved, got ${result.shape}'
	assert result.to_array() == [f64(4), 12]
}

// jvp must iterate exactly once per output element. A fixed iteration ceiling
// truncates larger outputs and makes vtl.from_array fail with a generic
// shape-mismatch error, so guard the source against reintroducing one.
fn test_jvp_has_no_fixed_iteration_cap() ! {
	src := os.read_file(os.join_path(os.dir(@FILE), 'functional_jvp.v'))!
	assert !src.contains('1_000_000'), 'jvp must not use a fixed 1_000_000 iteration cap'
	assert src.contains('0 .. output_size'), 'jvp loop must be bounded by output_size'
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
