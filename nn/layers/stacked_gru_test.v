module layers

import vtl
import vtl.autograd

fn stacked_gru_input(ctx &autograd.Context[f64], length int) !&autograd.Variable[f64] {
	mut values := []f64{len: length}
	for i in 0 .. length {
		values[i] = f64(i % 7) * 0.1 - 0.3
	}
	return ctx.variable(vtl.from_array(values, [3, 2, 4])!)
}

fn test_stacked_gru_forward_matches_manual_chain() ! {
	ctx := autograd.ctx[f64]()
	stacked := new_stacked_gru_layer[f64](ctx, 4, 5, 2)!
	input := stacked_gru_input(ctx, 3 * 2 * 4)!
	stacked_output := stacked.forward(input)!
	assert stacked_output.value.shape == [3, 2, 5]

	mut manual := input
	for layer in stacked.layers {
		manual = layer.forward(manual)!
	}
	assert stacked_output.value.to_array() == manual.value.to_array()
}

fn test_stacked_gru_with_state_matches_manual_layers() ! {
	ctx := autograd.ctx[f64]()
	stacked := new_stacked_gru_layer[f64](ctx, 4, 5, 2)!
	input := stacked_gru_input(ctx, 3 * 2 * 4)!
	mut state_values := []f64{len: 2 * 2 * 5}
	for i in 0 .. state_values.len {
		state_values[i] = f64(i % 5) * 0.05
	}
	h0 := ctx.variable(vtl.from_array(state_values, [2, 2, 5])!)
	output, final_state := stacked.forward_with_state(input, h0)!
	assert output.value.shape == [3, 2, 5]
	assert final_state.value.shape == [2, 2, 5]

	mut manual := input
	mut manual_states := []&autograd.Variable[f64]{cap: 2}
	for index, layer in stacked.layers {
		layer_state := h0.slice([index, index + 1])!.reshape([2, 5])!
		current, state := layer.forward_with_state(manual, layer_state)!
		manual = current
		manual_states << state
	}
	assert output.value.to_array() == manual.value.to_array()
	for index in 0 .. 2 {
		for j in 0 .. 2 * 5 {
			assert final_state.value.get_nth[f64](index * 2 * 5 + j) == manual_states[index].value.get_nth[f64](j)
		}
	}
}

fn test_stacked_gru_as_layer_composes() ! {
	ctx := autograd.ctx[f64]()
	layer := stacked_gru_layer[f64](ctx, 2, 3, 2)!
	input := ctx.variable(vtl.ones[f64]([4, 2, 2]))
	output := layer.forward(input)!
	assert output.value.shape == [4, 2, 3]
	assert layer.variables().len == 8
}

fn test_stacked_gru_backpropagates() ! {
	ctx := autograd.ctx[f64]()
	stacked := new_stacked_gru_layer[f64](ctx, 2, 3, 2)!
	input := ctx.variable(vtl.ones[f64]([2, 1, 2]))
	output := stacked.forward(input)!
	loss := output.sum()!
	loss.backprop()!
	assert input.grad != unsafe { nil }
	assert stacked.layers[0].w_ih.grad != unsafe { nil }
	assert stacked.layers[1].w_hh.grad != unsafe { nil }
}

fn test_stacked_gru_rejects_invalid_sizes() {
	ctx := autograd.ctx[f64]()
	if _ := new_stacked_gru_layer[f64](ctx, 0, 3, 2) {
		assert false, 'zero input size should be rejected'
	}
}

fn test_stacked_gru_rejects_wrong_input_width() ! {
	ctx := autograd.ctx[f64]()
	stacked := new_stacked_gru_layer[f64](ctx, 4, 5, 2)!
	input := ctx.variable(vtl.ones[f64]([3, 2, 3]))
	stacked.forward(input) or {
		assert err.msg().contains('shape')
		return
	}
	assert false, 'wrong input width should be rejected'
}

fn test_stacked_gru_rejects_wrong_state_shape() ! {
	ctx := autograd.ctx[f64]()
	stacked := new_stacked_gru_layer[f64](ctx, 4, 5, 2)!
	input := stacked_gru_input(ctx, 3 * 2 * 4)!
	h0 := ctx.variable(vtl.ones[f64]([2, 3, 5]))
	stacked.forward_with_state(input, h0) or {
		assert err.msg().contains('h0')
		return
	}
	assert false, 'wrong state shape should be rejected'
}
