module layers

import vtl
import vtl.autograd
import vtl.nn.types

// BidirectionalLSTMLayer runs one forward and one backward stacked LSTM over
// the same sequence and concatenates their outputs on the feature axis. Each
// direction owns half of the requested hidden size, so `hidden_size` is the
// TOTAL output width. This differs from PyTorch, where the hidden size is per
// direction: an unprojected bidirectional PyTorch LSTM emits twice that width.
pub struct BidirectionalLSTMLayer[T] {
pub:
	ctx         &autograd.Context[T]
	input_size  int
	hidden_size int
	num_layers  int
pub mut:
	forward_layer  &LSTMLayer[T]
	backward_layer &LSTMLayer[T]
}

// new_bidirectional_lstm_layer creates a bidirectional stacked LSTM. Hidden
// size must be positive and even, and the layer count must be positive.
pub fn new_bidirectional_lstm_layer[T](ctx &autograd.Context[T], input_size int, hidden_size int, num_layers int) !&BidirectionalLSTMLayer[T] {
	if input_size <= 0 || num_layers <= 0 {
		return error('bidirectional LSTM: input_size and num_layers must be positive')
	}
	if hidden_size <= 0 || hidden_size % 2 != 0 {
		return error('bidirectional LSTM: hidden_size must be positive and even')
	}
	direction_size := hidden_size / 2
	return &BidirectionalLSTMLayer[T]{
		ctx:            ctx
		input_size:     input_size
		hidden_size:    hidden_size
		num_layers:     num_layers
		forward_layer:  new_lstm_layer[T](ctx, input_size, direction_size, num_layers)
		backward_layer: new_lstm_layer[T](ctx, input_size, direction_size, num_layers)
	}
}

// bidirectional_lstm_layer creates a bidirectional LSTM wrapped as a
// types.Layer[T], so it composes inside Sequential and registers its
// parameters with optimizer.build_params.
pub fn bidirectional_lstm_layer[T](ctx &autograd.Context[T], input_size int, hidden_size int, num_layers int) !types.Layer[T] {
	return new_bidirectional_lstm_layer[T](ctx, input_size, hidden_size, num_layers)!.as_layer()
}

fn (l &BidirectionalLSTMLayer[T]) as_layer() types.Layer[T] {
	return types.layer[T](voidptr(l), bidirectional_lstm_layer_output_shape_dispatch[T],
		bidirectional_lstm_layer_variables_dispatch[T], bidirectional_lstm_layer_forward_dispatch[T])
}

// output_shape reports the concatenated feature width.
pub fn (l &BidirectionalLSTMLayer[T]) output_shape() []int {
	return [l.hidden_size]
}

// variables returns trainable parameters from both directions.
pub fn (l &BidirectionalLSTMLayer[T]) variables() []&autograd.Variable[T] {
	mut result := l.forward_layer.variables()
	result << l.backward_layer.variables()
	return result
}

fn zero_lstm_state[T](ctx &autograd.Context[T], num_layers int, batch int, hidden int) &autograd.Variable[T] {
	// The zero state is ephemeral input to each direction, not a parameter.
	// Tracking it would allocate four unused gradient buffers and register
	// extra backward gates in LSTMLayer.forward_with_state.
	return ctx.variable(vtl.zeros[T]([num_layers, batch, hidden], vtl.TensorData{}),
		requires_grad: false
	)
}

// forward produces [batch, sequence, hidden_size] output. The backward
// direction sees the sequence in reverse and its output is reversed back
// before concatenation, so result columns are forward features followed by
// backward features.
pub fn (l &BidirectionalLSTMLayer[T]) forward(input &autograd.Variable[T]) !&autograd.Variable[T] {
	if input.context != l.ctx {
		return error('bidirectional LSTM: input must use the layer context')
	}
	if input.value.shape.len != 3 || input.value.shape[2] != l.input_size {
		return error('bidirectional LSTM: expected [batch, sequence, ${l.input_size}] input')
	}
	batch := input.value.shape[0]
	direction_size := l.hidden_size / 2

	forward_hidden := zero_lstm_state[T](l.ctx, l.num_layers, batch, direction_size)
	forward_cell := zero_lstm_state[T](l.ctx, l.num_layers, batch, direction_size)
	backward_hidden := zero_lstm_state[T](l.ctx, l.num_layers, batch, direction_size)
	backward_cell := zero_lstm_state[T](l.ctx, l.num_layers, batch, direction_size)

	forward_output, _, _ := l.forward_layer.forward_with_state(input, forward_hidden, forward_cell)!
	reversed_input := input.flip(1)!
	reversed_output, _, _ := l.backward_layer.forward_with_state(reversed_input, backward_hidden, backward_cell)!
	backward_output := reversed_output.flip(1)!

	return autograd.concatenate[T]([forward_output, backward_output], vtl.AxisData{ axis: 2 })
}

fn bidirectional_lstm_layer_output_shape_dispatch[T](layer voidptr) []int {
	return unsafe { (&BidirectionalLSTMLayer[T](layer)).output_shape() }
}

fn bidirectional_lstm_layer_variables_dispatch[T](layer voidptr) []voidptr {
	vars := unsafe { (&BidirectionalLSTMLayer[T](layer)).variables() }
	return types.variable_ptrs_to_voidptrs[T](vars)
}

fn bidirectional_lstm_layer_forward_dispatch[T](layer voidptr, input voidptr) !voidptr {
	typed_input := unsafe { &autograd.Variable[T](input) }
	result := unsafe { (&BidirectionalLSTMLayer[T](layer)).forward(typed_input)! }
	return voidptr(result)
}
