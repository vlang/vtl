module layers

import math
import vtl
import vtl.autograd

fn bidirectional_test_input(ctx &autograd.Context[f64]) !&autograd.Variable[f64] {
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

fn bidirectional_direction_has_grad(variables []&autograd.Variable[f64]) bool {
	for variable in variables {
		if variable.grad.to_array().any(math.is_finite(it) && it != 0) {
			return true
		}
	}
	return false
}

fn test_bidirectional_lstm_forward_shape_and_variables() ! {
	ctx := autograd.ctx[f64]()
	layer := new_bidirectional_lstm_layer[f64](ctx, 2, 4, 2)!
	assert layer.output_shape() == [4]
	assert layer.variables().len == 16

	output := layer.forward(bidirectional_test_input(ctx)!)!
	assert output.value.shape == [2, 3, 4]
	assert output.value.to_array().all(math.is_finite(it))
}

fn test_bidirectional_lstm_propagates_gradients() ! {
	ctx := autograd.ctx[f64]()
	layer := new_bidirectional_lstm_layer[f64](ctx, 2, 4, 1)!
	input := bidirectional_test_input(ctx)!
	output := layer.forward(input)!
	mut loss := output.sum()!
	loss.backprop()!
	assert input.grad.shape == input.value.shape
	assert input.grad.to_array().any(it != 0)
	assert bidirectional_direction_has_grad(layer.forward_layer.variables()), 'forward direction must receive parameter gradients'
	assert bidirectional_direction_has_grad(layer.backward_layer.variables()), 'backward direction must receive parameter gradients'
}

fn test_bidirectional_lstm_is_deterministic() ! {
	ctx := autograd.ctx[f64]()
	layer := new_bidirectional_lstm_layer[f64](ctx, 2, 4, 1)!
	first := layer.forward(bidirectional_test_input(ctx)!)!
	second := layer.forward(bidirectional_test_input(ctx)!)!
	assert first.value.to_array() == second.value.to_array()
}

fn test_bidirectional_lstm_rejects_odd_hidden_size() ! {
	ctx := autograd.ctx[f64]()
	new_bidirectional_lstm_layer[f64](ctx, 2, 3, 1) or {
		assert err.msg().contains('even')
		return
	}
	assert false, 'odd hidden size should be rejected'
}

fn test_bidirectional_lstm_rejects_bad_input() ! {
	ctx := autograd.ctx[f64]()
	layer := new_bidirectional_lstm_layer[f64](ctx, 2, 4, 1)!
	bad_shape := ctx.variable(vtl.from_array([f64(0.1), 0.2, 0.3, 0.4, 0.5, 0.6], [2, 3, 1])!)
	layer.forward(bad_shape) or {
		assert err.msg().contains('expected [batch, sequence')
		return
	}
	assert false, 'wrong input size should be rejected'
}
