module autograd

import math
import vtl

fn vjp_assert_allclose(actual []f64, expected []f64, tol f64, label string) {
	assert actual.len == expected.len, '${label}: length mismatch ${actual.len} vs ${expected.len}'
	for i in 0 .. actual.len {
		diff := math.abs(actual[i] - expected[i])
		assert diff <= tol, '${label}[${i}]: analytic=${actual[i]} expected=${expected[i]} diff=${diff}'
	}
}

fn vjp_vector_fn(x &Variable[f64]) !&Variable[f64] {
	squared := x.multiply(x)!
	three := x.context.variable(vtl.from_array([f64(3.0)], [1])!, requires_grad: false)
	scaled := x.multiply(three)!
	return concatenate[f64]([squared, scaled], vtl.AxisData{ axis: 0 })
}

fn vjp_scalar_fn(x &Variable[f64]) !&Variable[f64] {
	cube := x.multiply(x)!.multiply(x)!
	two := x.context.variable(vtl.from_array([f64(2.0)], [1])!, requires_grad: false)
	linear := x.multiply(two)!
	return cube.add(linear)!.sum()!
}

fn test_vjp_matches_analytic_and_finite_differences() ! {
	c := ctx[f64]()
	input_vals := [f64(2.0), -1.5, 0.75]
	input := c.variable(vtl.from_array(input_vals, [3])!, requires_grad: true)
	cotangent_vals := [f64(1.0), -2.0, 0.5, 4.0, 1.5, -1.0]
	cotangent := vtl.from_array(cotangent_vals, [6])!

	out, pullback := vjp[f64](vjp_vector_fn, input, cotangent)!
	assert out.shape == [6]
	assert pullback.shape == [3]
	assert c.len() == 0
	assert input.grad.to_array() == [f64(0.0), 0.0, 0.0]

	// Analytic: d/dx_i (v1_i * x_i^2 + v2_i * 3*x_i) = 2*v1_i*x_i + 3*v2_i
	mut expected := []f64{len: 3}
	for i in 0 .. 3 {
		expected[i] = 2.0 * cotangent_vals[i] * input_vals[i] + 3.0 * cotangent_vals[i + 3]
	}
	vjp_assert_allclose(pullback.to_array(), expected, 1e-12, 'vjp_analytic')

	// Central finite-difference verification of v^T f(x)
	eps := 1e-6
	mut num_grad := []f64{len: 3}
	for i in 0 .. 3 {
		mut plus := input_vals.clone()
		mut minus := input_vals.clone()
		plus[i] += eps
		minus[i] -= eps
		c_p := ctx[f64]()
		out_p := vjp_vector_fn(c_p.variable(vtl.from_array(plus, [3])!, requires_grad: false))!
		c_m := ctx[f64]()
		out_m := vjp_vector_fn(c_m.variable(vtl.from_array(minus, [3])!, requires_grad: false))!
		mut dot_p := 0.0
		mut dot_m := 0.0
		for j in 0 .. 6 {
			dot_p += out_p.value.get_nth[f64](j) * cotangent_vals[j]
			dot_m += out_m.value.get_nth[f64](j) * cotangent_vals[j]
		}
		num_grad[i] = (dot_p - dot_m) / (2.0 * eps)
	}
	vjp_assert_allclose(pullback.to_array(), num_grad, 1e-6, 'vjp_finite_diff')
}

fn test_vjp_matches_jvp_transpose_identity() ! {
	c := ctx[f64]()
	input := c.variable(vtl.from_array([f64(1.2), -0.8, 2.5], [3])!, requires_grad: false)
	tangent := vtl.from_array([f64(0.5), -1.0, 2.0], [3])!
	cotangent := vtl.from_array([f64(-0.3), 1.4, 0.7, 2.1, -0.5, 1.8], [6])!

	jv := jvp[f64](vjp_vector_fn, input, tangent)!
	_, vj := vjp[f64](vjp_vector_fn, input, cotangent)!
	mut lhs := 0.0
	for i in 0 .. jv.size {
		lhs += jv.get_nth[f64](i) * cotangent.get_nth[f64](i)
	}
	mut rhs := 0.0
	for i in 0 .. vj.size {
		rhs += tangent.get_nth[f64](i) * vj.get_nth[f64](i)
	}
	assert math.abs(lhs - rhs) < 1e-11
}

fn test_value_and_grad_and_grad_with_finite_difference() ! {
	c := ctx[f64]()
	input_vals := [f64(-1.0), 0.5, 2.0, -0.25]
	input := c.variable(vtl.from_array(input_vals, [2, 2])!, requires_grad: true)

	val, g := value_and_grad[f64](vjp_scalar_fn, input)!
	g_only := grad[f64](vjp_scalar_fn, input)!
	assert val.shape == [1]
	assert g.shape == [2, 2]
	assert g_only.shape == [2, 2]
	vjp_assert_allclose(g.to_array(), g_only.to_array(), 1e-12, 'grad_equals_value_and_grad')

	mut expected_val := 0.0
	mut expected_grad := []f64{len: 4}
	for i, x in input_vals {
		expected_val += x * x * x + 2.0 * x
		expected_grad[i] = 3.0 * x * x + 2.0
	}
	assert math.abs(val.get_nth[f64](0) - expected_val) < 1e-12
	vjp_assert_allclose(g.to_array(), expected_grad, 1e-12, 'value_and_grad_analytic')

	eps := 1e-6
	mut num_grad := []f64{len: 4}
	for i in 0 .. 4 {
		mut plus := input_vals.clone()
		mut minus := input_vals.clone()
		plus[i] += eps
		minus[i] -= eps
		c_p := ctx[f64]()
		v_p := vjp_scalar_fn(c_p.variable(vtl.from_array(plus, [2, 2])!, requires_grad: false))!
		c_m := ctx[f64]()
		v_m := vjp_scalar_fn(c_m.variable(vtl.from_array(minus, [2, 2])!, requires_grad: false))!
		num_grad[i] = (v_p.value.get_nth[f64](0) - v_m.value.get_nth[f64](0)) / (2.0 * eps)
	}
	vjp_assert_allclose(g.to_array(), num_grad, 1e-6, 'value_and_grad_finite_diff')
}

fn test_value_and_grad_handles_zero_rank_scalar_and_strided_input() ! {
	c := ctx[f64]()
	base := vtl.from_array([f64(1.0), 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])!
	strided := base.transpose([1, 0])!
	assert !strided.is_row_major_contiguous()
	input := c.variable(strided, requires_grad: false)

	val, g := value_and_grad[f64](fn (x &Variable[f64]) !&Variable[f64] {
		return x.multiply(x)!.sum()!.reshape([])!
	}, input)!
	assert val.shape == []
	assert math.abs(val.get_nth[f64](0) - 91.0) < 1e-12
	assert g.shape == [3, 2]
	vjp_assert_allclose(g.to_array(), [f64(2.0), 8.0, 4.0, 10.0, 6.0, 12.0], 1e-12,
		'strided_grad')
}

fn test_vjp_and_grad_isolate_caller_graph_and_handle_constants() ! {
	c := ctx[f64]()
	x := c.variable(vtl.from_array([f64(2.0), 3.0], [2])!, requires_grad: true)
	pending := x.multiply(x)!
	nodes_before := c.len()
	assert nodes_before > 0

	val, g := value_and_grad[f64](fn (v &Variable[f64]) !&Variable[f64] {
		return v.context.variable(vtl.from_array([f64(5.0)], [1])!, requires_grad: false)
	}, x)!
	assert val.to_array() == [f64(5.0)]
	assert g.to_array() == [f64(0.0), 0.0]
	assert c.len() == nodes_before
	assert x.grad.to_array() == [f64(0.0), 0.0]
	_ = pending
}

fn test_vjp_f32_support() ! {
	c := ctx[f32]()
	x := c.variable(vtl.from_array([f32(1.5), -2.0], [2])!, requires_grad: false)
	cotangent := vtl.from_array([f32(2.0), -3.0], [2])!
	out, pullback := vjp[f32](fn (v &Variable[f32]) !&Variable[f32] {
		return v.multiply(v)!
	}, x, cotangent)!
	assert out.shape == [2]
	assert math.abs(f64(out.get_nth[f32](0)) - 2.25) < 1e-5
	assert math.abs(f64(out.get_nth[f32](1)) - 4.0) < 1e-5
	assert math.abs(f64(pullback.get_nth[f32](0)) - 6.0) < 1e-5
	assert math.abs(f64(pullback.get_nth[f32](1)) - 12.0) < 1e-5
}

fn test_vjp_rejects_empty_input() ! {
	c := ctx[f64]()
	input := c.variable(vtl.from_array([]f64{}, [0])!, requires_grad: false)
	cotangent := vtl.from_array([]f64{}, [0])!
	vjp[f64](vjp_vector_fn, input, cotangent) or {
		assert err.msg().contains('at least one element')
		return
	}
	assert false, 'empty input should be rejected'
}

fn test_vjp_rejects_cotangent_shape_mismatch() ! {
	c := ctx[f64]()
	input := c.variable(vtl.from_array([f64(1.0), 2.0], [2])!, requires_grad: false)
	cotangent := vtl.from_array([f64(1.0), 2.0], [2])!
	vjp[f64](vjp_vector_fn, input, cotangent) or {
		assert err.msg().contains('cotangent shape')
		return
	}
	assert false, 'cotangent shape mismatch should be rejected'
}

fn test_grad_rejects_non_scalar_output() ! {
	c := ctx[f64]()
	input := c.variable(vtl.from_array([f64(1.0), 2.0], [2])!, requires_grad: false)
	grad[f64](vjp_vector_fn, input) or {
		assert err.msg().contains('scalar')
		return
	}
	assert false, 'non-scalar output should be rejected by grad'
}

fn test_vjp_rejects_external_context_output() ! {
	external_ctx := ctx[f64]()
	external_var := external_ctx.variable(vtl.from_array([f64(2.0), 3.0], [2])!,
		requires_grad: true
	)
	external_out := external_var.multiply(external_var)!
	c := ctx[f64]()
	input := c.variable(vtl.from_array([f64(1.0), 2.0], [2])!, requires_grad: false)
	cotangent := vtl.from_array([f64(1.0), 1.0], [2])!
	vjp[f64](fn [external_out] (_ &Variable[f64]) !&Variable[f64] {
		return external_out
	}, input, cotangent) or {
		assert err.msg().contains('external autograd context')
		return
	}
	assert false, 'external context output should be rejected by vjp'
}

fn test_value_and_grad_rejects_external_context_output() ! {
	external_ctx := ctx[f64]()
	external_var := external_ctx.variable(vtl.from_array([f64(2.0), 3.0], [2])!,
		requires_grad: true
	)
	external_out := external_var.sum()!
	c := ctx[f64]()
	input := c.variable(vtl.from_array([f64(1.0), 2.0], [2])!, requires_grad: false)
	value_and_grad[f64](fn [external_out] (_ &Variable[f64]) !&Variable[f64] {
		return external_out
	}, input) or {
		assert err.msg().contains('external autograd context')
		return
	}
	assert false, 'external context output should be rejected by value_and_grad'
}

fn test_vjp_rejects_external_leaf_variable_empty_context() ! {
	external_ctx := ctx[f64]()
	external_leaf := external_ctx.variable(vtl.from_array([f64(2.0), 3.0], [2])!,
		requires_grad: true
	)
	c := ctx[f64]()
	input := c.variable(vtl.from_array([f64(1.0), 2.0], [2])!, requires_grad: false)
	cotangent := vtl.from_array([f64(1.0), 1.0], [2])!
	vjp[f64](fn [external_leaf] (_ &Variable[f64]) !&Variable[f64] {
		return external_leaf
	}, input, cotangent) or {
		assert err.msg().contains('external autograd context')
		return
	}
	assert false, 'external leaf variable from a distinct Context must be rejected by vjp'
}

fn test_value_and_grad_rejects_external_leaf_variable_empty_context() ! {
	external_ctx := ctx[f64]()
	external_leaf := external_ctx.variable(vtl.from_array([f64(2.0)], [1])!,
		requires_grad: true
	)
	c := ctx[f64]()
	input := c.variable(vtl.from_array([f64(1.0)], [1])!, requires_grad: false)
	value_and_grad[f64](fn [external_leaf] (_ &Variable[f64]) !&Variable[f64] {
		return external_leaf
	}, input) or {
		assert err.msg().contains('external autograd context')
		return
	}
	assert false, 'external leaf variable from a distinct Context must be rejected by value_and_grad'
}
