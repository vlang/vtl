module layers

import math
import vtl
import vtl.autograd

fn gru_bidirectional_test_input(ctx &autograd.Context[f64]) !&autograd.Variable[f64] {
	return ctx.variable(vtl.from_array([
		f64(0.2),
		-0.1,
		0.4,
		0.3,
		-0.2,
		0.5,
		0.1,
		-0.3,
		0.6,
		0.2,
		-0.4,
		0.5,
	], [2, 3, 2])!, requires_grad: true)
}

fn gru_direction_has_grad[T](variables []&autograd.Variable[T]) bool {
	for variable in variables {
		if variable.grad.to_array().any(math.is_finite(it) && it != 0) {
			return true
		}
	}
	return false
}

fn gru_assert_allclose(actual []f64, expected []f64, tol f64, label string) {
	assert actual.len == expected.len, '${label}: length mismatch ${actual.len} vs ${expected.len}'
	for i in 0 .. actual.len {
		diff := math.abs(actual[i] - expected[i])
		assert diff <= tol, '${label}[${i}]: analytic=${actual[i]} numerical=${expected[i]} diff=${diff}'
	}
}

fn set_deterministic_gru_weights(mut layer GRULayer[f64], seed_offset f64) ! {
	mut vars := layer.variables()
	for p_idx in 0 .. vars.len {
		mut p := vars[p_idx]
		mut data := []f64{len: p.value.size()}
		for i in 0 .. data.len {
			data[i] = 0.05 * f64((i + p_idx + 1) % 7 - 3) + seed_offset
		}
		p.value = vtl.from_array(data, p.value.shape)!
	}
}

fn test_stacked_gru_forward_and_seq_first_match() ! {
	ctx := autograd.ctx[f64]()
	layer := new_stacked_gru_layer[f64](ctx, 2, 3, 2)!
	assert layer.output_shape() == [3]
	assert layer.variables().len == 8

	batch_input := gru_bidirectional_test_input(ctx)!
	seq_input := ctx.variable(batch_input.value.transpose([1, 0, 2])!.clone(), requires_grad: true)
	batch_out := layer.forward(batch_input)!
	seq_out := layer.forward_seq_first(seq_input)!
	assert batch_out.value.shape == [2, 3, 3]
	assert seq_out.value.shape == [3, 2, 3]

	batch_vals := batch_out.value.to_array()
	seq_vals := seq_out.value.to_array()
	for b in 0 .. 2 {
		for t in 0 .. 3 {
			for f in 0 .. 3 {
				b_idx := b * 3 * 3 + t * 3 + f
				s_idx := t * 2 * 3 + b * 3 + f
				assert math.abs(batch_vals[b_idx] - seq_vals[s_idx]) < 1e-12
			}
		}
	}
}

fn test_stacked_gru_finite_difference_gradients() ! {
	mut ctx := autograd.ctx[f64]()
	mut layer := new_stacked_gru_layer[f64](ctx, 2, 2, 2)!
	for idx in 0 .. layer.layers.len {
		mut sublayer := layer.layers[idx]
		set_deterministic_gru_weights(mut sublayer, 0.03 * f64(idx))!
	}

	input_data := [f64(0.2), -0.1, 0.4, 0.3, -0.2, 0.5, 0.1, -0.3]
	h0_data := [f64(0.1), -0.2, 0.05, 0.15, -0.1, 0.25, -0.05, 0.3]
	input := ctx.variable(vtl.from_array(input_data, [2, 2, 2])!, requires_grad: true)
	h0 := ctx.variable(vtl.from_array(h0_data, [2, 2, 2])!, requires_grad: true)

	output, final_state := layer.forward_with_state(input, h0)!
	assert output.value.shape == [2, 2, 2]
	assert final_state.value.shape == [2, 2, 2]
	mut loss := output.sum()!.add(final_state.sum()!)!
	loss.backprop()!

	eps := 1e-6
	mut num_input := []f64{len: input_data.len}
	for i in 0 .. input_data.len {
		mut plus := input_data.clone()
		mut minus := input_data.clone()
		plus[i] += eps
		minus[i] -= eps
		ctx.clear_graph()
		out_p, st_p := layer.forward_with_state(ctx.variable(vtl.from_array(plus, [2, 2, 2])!,
			requires_grad: false
		), ctx.variable(vtl.from_array(h0_data, [2, 2, 2])!,
			requires_grad: false
		))!
		out_m, st_m := layer.forward_with_state(ctx.variable(vtl.from_array(minus, [2, 2, 2])!,
			requires_grad: false
		), ctx.variable(vtl.from_array(h0_data, [2, 2, 2])!,
			requires_grad: false
		))!
		loss_p := out_p.sum()!.value.get_nth(0) + st_p.sum()!.value.get_nth(0)
		loss_m := out_m.sum()!.value.get_nth(0) + st_m.sum()!.value.get_nth(0)
		num_input[i] = (loss_p - loss_m) / (2.0 * eps)
	}
	gru_assert_allclose(input.grad.to_array(), num_input, 1e-5, 'stacked_gru_input_grad')

	mut num_h0 := []f64{len: h0_data.len}
	for i in 0 .. h0_data.len {
		mut plus := h0_data.clone()
		mut minus := h0_data.clone()
		plus[i] += eps
		minus[i] -= eps
		ctx.clear_graph()
		out_p, st_p := layer.forward_with_state(ctx.variable(vtl.from_array(input_data, [
			2,
			2,
			2,
		])!,
			requires_grad: false
		), ctx.variable(vtl.from_array(plus, [2, 2, 2])!,
			requires_grad: false
		))!
		out_m, st_m := layer.forward_with_state(ctx.variable(vtl.from_array(input_data, [
			2,
			2,
			2,
		])!,
			requires_grad: false
		), ctx.variable(vtl.from_array(minus, [2, 2, 2])!,
			requires_grad: false
		))!
		loss_p := out_p.sum()!.value.get_nth(0) + st_p.sum()!.value.get_nth(0)
		loss_m := out_m.sum()!.value.get_nth(0) + st_m.sum()!.value.get_nth(0)
		num_h0[i] = (loss_p - loss_m) / (2.0 * eps)
	}
	gru_assert_allclose(h0.grad.to_array(), num_h0, 1e-5, 'stacked_gru_h0_grad')

	mut vars := layer.variables()
	for param_idx in 0 .. vars.len {
		mut p := vars[param_idx]
		orig := p.value.to_array()
		mut num_param := []f64{len: orig.len}
		for i in 0 .. orig.len {
			mut plus := orig.clone()
			mut minus := orig.clone()
			plus[i] += eps
			minus[i] -= eps
			p.value = vtl.from_array(plus, p.value.shape)!
			ctx.clear_graph()
			out_p, st_p := layer.forward_with_state(ctx.variable(vtl.from_array(input_data, [
				2,
				2,
				2,
			])!, requires_grad: false), ctx.variable(vtl.from_array(h0_data, [2, 2, 2])!,
				requires_grad: false
			))!
			p.value = vtl.from_array(minus, p.value.shape)!
			ctx.clear_graph()
			out_m, st_m := layer.forward_with_state(ctx.variable(vtl.from_array(input_data, [
				2,
				2,
				2,
			])!, requires_grad: false), ctx.variable(vtl.from_array(h0_data, [2, 2, 2])!,
				requires_grad: false
			))!
			loss_p := out_p.sum()!.value.get_nth(0) + st_p.sum()!.value.get_nth(0)
			loss_m := out_m.sum()!.value.get_nth(0) + st_m.sum()!.value.get_nth(0)
			num_param[i] = (loss_p - loss_m) / (2.0 * eps)
		}
		p.value = vtl.from_array(orig, p.value.shape)!
		gru_assert_allclose(p.grad.to_array(), num_param, 1e-5, 'stacked_gru_param_${param_idx}')
	}
}

fn test_bidirectional_gru_forward_shape_and_seq_first() ! {
	ctx := autograd.ctx[f64]()
	layer := new_bidirectional_gru_layer[f64](ctx, 2, 4, 2)!
	assert layer.output_shape() == [4]
	assert layer.variables().len == 16

	batch_input := gru_bidirectional_test_input(ctx)!
	seq_input := ctx.variable(batch_input.value.transpose([1, 0, 2])!.clone(), requires_grad: true)
	batch_out := layer.forward(batch_input)!
	seq_out := layer.forward_seq_first(seq_input)!
	assert batch_out.value.shape == [2, 3, 4]
	assert seq_out.value.shape == [3, 2, 4]
	assert batch_out.value.to_array().all(math.is_finite(it))

	batch_vals := batch_out.value.to_array()
	seq_vals := seq_out.value.to_array()
	for b in 0 .. 2 {
		for t in 0 .. 3 {
			for f in 0 .. 4 {
				b_idx := b * 3 * 4 + t * 4 + f
				s_idx := t * 2 * 4 + b * 4 + f
				assert math.abs(batch_vals[b_idx] - seq_vals[s_idx]) < 1e-12
			}
		}
	}
}

fn test_bidirectional_gru_finite_difference_gradients() ! {
	mut ctx := autograd.ctx[f64]()
	mut layer := new_bidirectional_gru_layer[f64](ctx, 2, 4, 2)!
	for idx in 0 .. layer.forward_layer.layers.len {
		mut sublayer := layer.forward_layer.layers[idx]
		set_deterministic_gru_weights(mut sublayer, 0.02 * f64(idx))!
	}
	for idx in 0 .. layer.backward_layer.layers.len {
		mut sublayer := layer.backward_layer.layers[idx]
		set_deterministic_gru_weights(mut sublayer, -0.02 * f64(idx + 1))!
	}

	input_data := [f64(0.2), -0.1, 0.4, 0.3, -0.2, 0.5, 0.1, -0.3]
	h0_data := [f64(0.1), -0.2, 0.05, 0.15, -0.1, 0.25, -0.05, 0.3, 0.12, -0.08, 0.2, -0.15, 0.07,
		0.18, -0.11, 0.09]
	input := ctx.variable(vtl.from_array(input_data, [2, 2, 2])!, requires_grad: true)
	h0 := ctx.variable(vtl.from_array(h0_data, [4, 2, 2])!, requires_grad: true)

	output, final_state := layer.forward_with_state(input, h0)!
	assert output.value.shape == [2, 2, 4]
	assert final_state.value.shape == [4, 2, 2]
	mut loss := output.sum()!.add(final_state.sum()!)!
	loss.backprop()!

	assert gru_direction_has_grad(layer.forward_layer.variables()), 'forward direction must receive parameter gradients'
	assert gru_direction_has_grad(layer.backward_layer.variables()), 'backward direction must receive parameter gradients'

	eps := 1e-6
	mut num_input := []f64{len: input_data.len}
	for i in 0 .. input_data.len {
		mut plus := input_data.clone()
		mut minus := input_data.clone()
		plus[i] += eps
		minus[i] -= eps
		ctx.clear_graph()
		out_p, st_p := layer.forward_with_state(ctx.variable(vtl.from_array(plus, [2, 2, 2])!,
			requires_grad: false
		), ctx.variable(vtl.from_array(h0_data, [4, 2, 2])!,
			requires_grad: false
		))!
		out_m, st_m := layer.forward_with_state(ctx.variable(vtl.from_array(minus, [2, 2, 2])!,
			requires_grad: false
		), ctx.variable(vtl.from_array(h0_data, [4, 2, 2])!,
			requires_grad: false
		))!
		loss_p := out_p.sum()!.value.get_nth(0) + st_p.sum()!.value.get_nth(0)
		loss_m := out_m.sum()!.value.get_nth(0) + st_m.sum()!.value.get_nth(0)
		num_input[i] = (loss_p - loss_m) / (2.0 * eps)
	}
	gru_assert_allclose(input.grad.to_array(), num_input, 1e-5, 'bidirectional_gru_input_grad')

	mut num_h0 := []f64{len: h0_data.len}
	for i in 0 .. h0_data.len {
		mut plus := h0_data.clone()
		mut minus := h0_data.clone()
		plus[i] += eps
		minus[i] -= eps
		ctx.clear_graph()
		out_p, st_p := layer.forward_with_state(ctx.variable(vtl.from_array(input_data, [
			2,
			2,
			2,
		])!,
			requires_grad: false
		), ctx.variable(vtl.from_array(plus, [4, 2, 2])!,
			requires_grad: false
		))!
		out_m, st_m := layer.forward_with_state(ctx.variable(vtl.from_array(input_data, [
			2,
			2,
			2,
		])!,
			requires_grad: false
		), ctx.variable(vtl.from_array(minus, [4, 2, 2])!,
			requires_grad: false
		))!
		loss_p := out_p.sum()!.value.get_nth(0) + st_p.sum()!.value.get_nth(0)
		loss_m := out_m.sum()!.value.get_nth(0) + st_m.sum()!.value.get_nth(0)
		num_h0[i] = (loss_p - loss_m) / (2.0 * eps)
	}
	gru_assert_allclose(h0.grad.to_array(), num_h0, 1e-5, 'bidirectional_gru_h0_grad')

	mut vars := layer.variables()
	for param_idx in 0 .. vars.len {
		mut p := vars[param_idx]
		orig := p.value.to_array()
		mut num_param := []f64{len: orig.len}
		for i in 0 .. orig.len {
			mut plus := orig.clone()
			mut minus := orig.clone()
			plus[i] += eps
			minus[i] -= eps
			p.value = vtl.from_array(plus, p.value.shape)!
			ctx.clear_graph()
			out_p, st_p := layer.forward_with_state(ctx.variable(vtl.from_array(input_data, [
				2,
				2,
				2,
			])!, requires_grad: false), ctx.variable(vtl.from_array(h0_data, [4, 2, 2])!,
				requires_grad: false
			))!
			p.value = vtl.from_array(minus, p.value.shape)!
			ctx.clear_graph()
			out_m, st_m := layer.forward_with_state(ctx.variable(vtl.from_array(input_data, [
				2,
				2,
				2,
			])!, requires_grad: false), ctx.variable(vtl.from_array(h0_data, [4, 2, 2])!,
				requires_grad: false
			))!
			loss_p := out_p.sum()!.value.get_nth(0) + st_p.sum()!.value.get_nth(0)
			loss_m := out_m.sum()!.value.get_nth(0) + st_m.sum()!.value.get_nth(0)
			num_param[i] = (loss_p - loss_m) / (2.0 * eps)
		}
		p.value = vtl.from_array(orig, p.value.shape)!
		gru_assert_allclose(p.grad.to_array(), num_param, 1e-5, 'bidirectional_gru_param_${param_idx}')
	}
}

fn test_bidirectional_gru_f32_forward_backward() ! {
	ctx := autograd.ctx[f32]()
	input := ctx.variable(vtl.from_array([
		f32(0.25),
		-0.5,
		0.75,
		0.1,
		-0.3,
		0.6,
		-0.2,
		0.4,
		0.15,
		0.8,
		-0.1,
		0.35,
	], [2, 3, 2])!, requires_grad: true)
	layer := bidirectional_gru_layer[f32](ctx, 2, 4, 2)!
	assert layer.output_shape() == [4]
	assert layer.variables().len == 16

	output := layer.forward(input)!
	assert output.value.shape == [2, 3, 4]
	assert output.value.to_array().all(math.is_finite(it))
	mut loss := output.sum()!
	loss.backprop()!
	assert input.grad.to_array().any(math.is_finite(it) && it != 0)
	for param in layer.variables() {
		assert param.grad.to_array().any(math.is_finite(it) && it != 0)
	}
}

fn test_bidirectional_gru_rejects_odd_hidden_size() ! {
	ctx := autograd.ctx[f64]()
	new_bidirectional_gru_layer[f64](ctx, 2, 3, 1) or {
		assert err.msg().contains('even')
		return
	}
	assert false, 'odd hidden size should be rejected'
}

fn test_stacked_gru_rejects_non_positive_dims() ! {
	ctx := autograd.ctx[f64]()
	new_stacked_gru_layer[f64](ctx, 2, 4, 0) or {
		assert err.msg().contains('positive')
		return
	}
	assert false, 'non-positive num_layers should be rejected'
}

fn test_bidirectional_gru_rejects_bad_input_shape() ! {
	ctx := autograd.ctx[f64]()
	layer := new_bidirectional_gru_layer[f64](ctx, 2, 4, 1)!
	bad_shape := ctx.variable(vtl.from_array([f64(0.1), 0.2, 0.3, 0.4, 0.5, 0.6], [2, 3, 1])!)
	layer.forward(bad_shape) or {
		assert err.msg().contains('expected [batch, sequence')
		return
	}
	assert false, 'wrong input feature size should be rejected'
}

fn test_bidirectional_gru_rejects_bad_state_shape() ! {
	ctx := autograd.ctx[f64]()
	layer := new_bidirectional_gru_layer[f64](ctx, 2, 4, 2)!
	input := gru_bidirectional_test_input(ctx)!
	bad_h0 := ctx.variable(vtl.zeros[f64]([2, 2, 2]))
	layer.forward_with_state(input, bad_h0) or {
		assert err.msg().contains('initial state h0')
		return
	}
	assert false, 'wrong initial state shape should be rejected'
}
