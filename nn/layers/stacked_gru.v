module layers

import vtl
import vtl.autograd
import vtl.nn.types

// StackedGRULayer chains several single-layer GRUs over a sequence. The first
// layer maps the input size and every later layer maps the shared hidden size.
// Inputs and outputs use [sequence, batch, features] layout.
pub struct StackedGRULayer[T] {
pub:
	ctx         &autograd.Context[T]
	input_size  int
	hidden_size int
	num_layers  int
	layers      []&GRULayer[T]
}

// new_stacked_gru_layer validates sizes and creates num_layers GRUs.
pub fn new_stacked_gru_layer[T](ctx &autograd.Context[T], input_size int, hidden_size int, num_layers int) !&StackedGRULayer[T] {
	if input_size <= 0 || hidden_size <= 0 || num_layers <= 0 {
		return error('stacked GRU: input_size, hidden_size and num_layers must be positive')
	}
	mut layers := []&GRULayer[T]{cap: num_layers}
	for index in 0 .. num_layers {
		layer_input := if index == 0 { input_size } else { hidden_size }
		layers << new_gru_layer[T](ctx, layer_input, hidden_size)
	}
	return &StackedGRULayer[T]{
		ctx:         ctx
		input_size:  input_size
		hidden_size: hidden_size
		num_layers:  num_layers
		layers:      layers
	}
}

// stacked_gru_layer wraps a stacked GRU as a types.Layer[T] so it composes in
// Sequential and registers its parameters with optimizer.build_params.
pub fn stacked_gru_layer[T](ctx &autograd.Context[T], input_size int, hidden_size int, num_layers int) !types.Layer[T] {
	return new_stacked_gru_layer[T](ctx, input_size, hidden_size, num_layers)!.as_layer()
}

fn (l &StackedGRULayer[T]) as_layer() types.Layer[T] {
	return types.layer[T](voidptr(l), stacked_gru_layer_output_shape_dispatch[T],
		stacked_gru_layer_variables_dispatch[T], stacked_gru_layer_forward_dispatch[T])
}

// output_shape reports the hidden width of the last layer.
pub fn (l &StackedGRULayer[T]) output_shape() []int {
	return [l.hidden_size]
}

// variables returns every layer's trainable parameters in layer order.
pub fn (l &StackedGRULayer[T]) variables() []&autograd.Variable[T] {
	mut result := []&autograd.Variable[T]{}
	for layer in l.layers {
		result << layer.variables()
	}
	return result
}

// forward runs every layer in order from zero initial state.
pub fn (l &StackedGRULayer[T]) forward(input &autograd.Variable[T]) !&autograd.Variable[T] {
	if input.context != l.ctx {
		return error('stacked GRU: input must use the layer context')
	}
	if input.value.shape.len != 3 || input.value.shape[2] != l.input_size {
		return error('stacked GRU: input must have shape [sequence, batch, ${l.input_size}]')
	}
	mut current := input
	for layer in l.layers {
		current = layer.forward(current)!
	}
	return current
}

// forward_with_state runs every layer from an explicit initial state of shape
// [num_layers, batch, hidden] and returns the output sequence plus the final
// state in the same stacked layout. Gradients flow back into h0.
pub fn (l &StackedGRULayer[T]) forward_with_state(input &autograd.Variable[T], h0 &autograd.Variable[T]) !(&autograd.Variable[T], &autograd.Variable[T]) {
	if input.context != l.ctx || h0.context != l.ctx {
		return error('stacked GRU: input, h0, and layers must share the context')
	}
	if input.value.shape.len != 3 || input.value.shape[2] != l.input_size {
		return error('stacked GRU: input must have shape [sequence, batch, ${l.input_size}]')
	}
	batch := input.value.shape[1]
	expected_state_shape := [l.num_layers, batch, l.hidden_size]
	if h0.value.shape != expected_state_shape {
		return error('stacked GRU: h0 must have shape ${expected_state_shape}')
	}
	mut current := input
	mut final_states := []&autograd.Variable[T]{cap: l.num_layers}
	for index, layer in l.layers {
		layer_state := h0.slice([index, index + 1])!.reshape([batch, l.hidden_size])!
		next, final_state := layer.forward_with_state(current, layer_state)!
		current = next
		final_states << final_state
	}
	final := autograd.stack[T](final_states, vtl.AxisData{ axis: 0 })!
	return current, final
}

fn stacked_gru_layer_output_shape_dispatch[T](layer voidptr) []int {
	return unsafe { (&StackedGRULayer[T](layer)).output_shape() }
}

fn stacked_gru_layer_variables_dispatch[T](layer voidptr) []voidptr {
	vars := unsafe { (&StackedGRULayer[T](layer)).variables() }
	return types.variable_ptrs_to_voidptrs[T](vars)
}

fn stacked_gru_layer_forward_dispatch[T](layer voidptr, input voidptr) !voidptr {
	typed_input := unsafe { &autograd.Variable[T](input) }
	result := unsafe { (&StackedGRULayer[T](layer)).forward(typed_input)! }
	return voidptr(result)
}
