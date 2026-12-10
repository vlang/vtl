module layers

import vtl
import vtl.autograd
import vtl.nn.types

// StackedGRULayer composes `num_layers` unidirectional GRU layers in sequence.
// Canonical `forward` and `forward_with_state` use `[batch, sequence, features]`
// layout, matching LSTMLayer, BidirectionalLSTMLayer, and Sequential.
// Use `forward_seq_first` or `forward_seq_first_with_state` when inputs already
// use `[sequence, batch, features]` layout.
pub struct StackedGRULayer[T] {
pub:
	ctx         &autograd.Context[T]
	input_size  int
	hidden_size int
	num_layers  int
pub mut:
	layers      []&GRULayer[T]
	w_ih_layers []&autograd.Variable[T]
	w_hh_layers []&autograd.Variable[T]
	b_ih_layers []&autograd.Variable[T]
	b_hh_layers []&autograd.Variable[T]
}

// new_stacked_gru_layer creates a multi-layer unidirectional GRU with explicit
// validation of positive dimensions and layer count.
pub fn new_stacked_gru_layer[T](ctx &autograd.Context[T], input_size int, hidden_size int, num_layers int) !&StackedGRULayer[T] {
	if input_size <= 0 || hidden_size <= 0 || num_layers <= 0 {
		return error('stacked GRU: input_size, hidden_size, and num_layers must be positive')
	}
	mut layers_list := []&GRULayer[T]{cap: num_layers}
	mut w_ih_layers := []&autograd.Variable[T]{cap: num_layers}
	mut w_hh_layers := []&autograd.Variable[T]{cap: num_layers}
	mut b_ih_layers := []&autograd.Variable[T]{cap: num_layers}
	mut b_hh_layers := []&autograd.Variable[T]{cap: num_layers}
	for index in 0 .. num_layers {
		layer_input_size := if index == 0 { input_size } else { hidden_size }
		gru := new_gru_layer[T](ctx, layer_input_size, hidden_size)
		layers_list << gru
		w_ih_layers << gru.w_ih
		w_hh_layers << gru.w_hh
		b_ih_layers << gru.b_ih
		b_hh_layers << gru.b_hh
	}
	return &StackedGRULayer[T]{
		ctx:         ctx
		input_size:  input_size
		hidden_size: hidden_size
		num_layers:  num_layers
		layers:      layers_list
		w_ih_layers: w_ih_layers
		w_hh_layers: w_hh_layers
		b_ih_layers: b_ih_layers
		b_hh_layers: b_hh_layers
	}
}

// stacked_gru_layer creates a stacked GRU wrapped as a types.Layer[T] for
// Sequential composition and optimizer parameter registration.
pub fn stacked_gru_layer[T](ctx &autograd.Context[T], input_size int, hidden_size int, num_layers int) !types.Layer[T] {
	return new_stacked_gru_layer[T](ctx, input_size, hidden_size, num_layers)!.as_layer()
}

fn (l &StackedGRULayer[T]) as_layer() types.Layer[T] {
	return types.layer[T](voidptr(l), stacked_gru_layer_output_shape_dispatch[T],
		stacked_gru_layer_variables_dispatch[T], stacked_gru_layer_forward_dispatch[T])
}

// output_shape reports the trailing feature width [hidden_size].
pub fn (l &StackedGRULayer[T]) output_shape() []int {
	return [l.hidden_size]
}

// variables returns all trainable parameters ordered layer by layer.
pub fn (l &StackedGRULayer[T]) variables() []&autograd.Variable[T] {
	mut result := []&autograd.Variable[T]{cap: 4 * l.num_layers}
	for layer in l.layers {
		result << layer.variables()
	}
	return result
}

// forward_seq_first runs the stacked GRU over `[sequence, batch, input_size]`
// input with zero initial hidden states and returns `[sequence, batch, hidden_size]`.
pub fn (l &StackedGRULayer[T]) forward_seq_first(input &autograd.Variable[T]) !&autograd.Variable[T] {
	if input.context != l.ctx {
		return error('stacked GRU: input must use the layer context')
	}
	if input.value.shape.len != 3 || input.value.shape[2] != l.input_size {
		return error('stacked GRU: expected [sequence, batch, ${l.input_size}] input')
	}
	mut current := input
	for layer in l.layers {
		current = layer.forward(current)!
	}
	return current
}

// forward_seq_first_with_state runs the stacked GRU over `[sequence, batch, input_size]`
// input with initial state `h0` of shape `[num_layers, batch, hidden_size]`.
pub fn (l &StackedGRULayer[T]) forward_seq_first_with_state(input &autograd.Variable[T], h0 &autograd.Variable[T]) !(&autograd.Variable[T], &autograd.Variable[T]) {
	if input.context != l.ctx || h0.context != l.ctx {
		return error('stacked GRU: input, h0, and layer must use the same autograd context')
	}
	if input.value.shape.len != 3 || input.value.shape[2] != l.input_size {
		return error('stacked GRU: expected [sequence, batch, ${l.input_size}] input')
	}
	batch := input.value.shape[1]
	expected_state_shape := [l.num_layers, batch, l.hidden_size]
	if h0.value.shape != expected_state_shape {
		return error('stacked GRU: initial state h0 must have shape ${expected_state_shape}')
	}
	mut current := input
	mut final_states := []&autograd.Variable[T]{cap: l.num_layers}
	for index, layer in l.layers {
		h0_layer := h0.slice([index])!.reshape([batch, l.hidden_size])!
		next_seq, final_state := layer.forward_with_state(current, h0_layer)!
		current = next_seq
		final_states << final_state.reshape([1, batch, l.hidden_size])!
	}
	stacked_final := autograd.concatenate[T](final_states, vtl.AxisData{ axis: 0 })!
	return current, stacked_final
}

// forward runs the stacked GRU over `[batch, sequence, input_size]` input with
// zero initial hidden states and returns `[batch, sequence, hidden_size]`.
pub fn (l &StackedGRULayer[T]) forward(input &autograd.Variable[T]) !&autograd.Variable[T] {
	if input.context != l.ctx {
		return error('stacked GRU: input must use the layer context')
	}
	if input.value.shape.len != 3 || input.value.shape[2] != l.input_size {
		return error('stacked GRU: expected [batch, sequence, ${l.input_size}] input')
	}
	seq_first := input.transpose_op([1, 0, 2])!
	output_seq_first := l.forward_seq_first(seq_first)!
	return output_seq_first.transpose_op([1, 0, 2])
}

// forward_with_state runs the stacked GRU over `[batch, sequence, input_size]`
// input with initial state `h0` of shape `[num_layers, batch, hidden_size]`,
// returning `(output, final_state)`.
pub fn (l &StackedGRULayer[T]) forward_with_state(input &autograd.Variable[T], h0 &autograd.Variable[T]) !(&autograd.Variable[T], &autograd.Variable[T]) {
	if input.context != l.ctx || h0.context != l.ctx {
		return error('stacked GRU: input, h0, and layer must use the same autograd context')
	}
	if input.value.shape.len != 3 || input.value.shape[2] != l.input_size {
		return error('stacked GRU: expected [batch, sequence, ${l.input_size}] input')
	}
	seq_first := input.transpose_op([1, 0, 2])!
	output_seq_first, final_state := l.forward_seq_first_with_state(seq_first, h0)!
	return output_seq_first.transpose_op([1, 0, 2])!, final_state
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

// BidirectionalGRULayer runs one forward and one backward stacked GRU over the
// same `[batch, sequence, features]` sequence and concatenates their outputs on
// the feature axis. Each direction owns half of the requested hidden size, so
// `hidden_size` is the TOTAL concatenated output width (matching
// BidirectionalLSTMLayer). This differs from PyTorch, where `hidden_size` is
// per direction and a bidirectional GRU emits `2 * hidden_size` features.
pub struct BidirectionalGRULayer[T] {
pub:
	ctx         &autograd.Context[T]
	input_size  int
	hidden_size int
	num_layers  int
pub mut:
	forward_layer  &StackedGRULayer[T]
	backward_layer &StackedGRULayer[T]
}

// new_bidirectional_gru_layer creates a bidirectional stacked GRU. `hidden_size`
// must be positive and even (total concatenated width across both directions),
// and `input_size` and `num_layers` must be positive.
pub fn new_bidirectional_gru_layer[T](ctx &autograd.Context[T], input_size int, hidden_size int, num_layers int) !&BidirectionalGRULayer[T] {
	if input_size <= 0 || num_layers <= 0 {
		return error('bidirectional GRU: input_size and num_layers must be positive')
	}
	if hidden_size <= 0 || hidden_size % 2 != 0 {
		return error('bidirectional GRU: hidden_size must be positive and even')
	}
	direction_size := hidden_size / 2
	return &BidirectionalGRULayer[T]{
		ctx:            ctx
		input_size:     input_size
		hidden_size:    hidden_size
		num_layers:     num_layers
		forward_layer:  new_stacked_gru_layer[T](ctx, input_size, direction_size, num_layers)!
		backward_layer: new_stacked_gru_layer[T](ctx, input_size, direction_size, num_layers)!
	}
}

// bidirectional_gru_layer creates a bidirectional GRU wrapped as a
// types.Layer[T] so it composes inside Sequential and registers parameters
// with optimizer.build_params.
pub fn bidirectional_gru_layer[T](ctx &autograd.Context[T], input_size int, hidden_size int, num_layers int) !types.Layer[T] {
	return new_bidirectional_gru_layer[T](ctx, input_size, hidden_size, num_layers)!.as_layer()
}

fn (l &BidirectionalGRULayer[T]) as_layer() types.Layer[T] {
	return types.layer[T](voidptr(l), bidirectional_gru_layer_output_shape_dispatch[T],
		bidirectional_gru_layer_variables_dispatch[T], bidirectional_gru_layer_forward_dispatch[T])
}

// output_shape reports the concatenated feature width [hidden_size].
pub fn (l &BidirectionalGRULayer[T]) output_shape() []int {
	return [l.hidden_size]
}

// variables returns trainable parameters from both directions.
pub fn (l &BidirectionalGRULayer[T]) variables() []&autograd.Variable[T] {
	mut result := l.forward_layer.variables()
	result << l.backward_layer.variables()
	return result
}

// forward produces `[batch, sequence, hidden_size]` output. The backward
// direction sees the sequence in reverse along axis 1 and its output is
// reversed back before concatenation, so trailing features contain forward
// states followed by backward states.
pub fn (l &BidirectionalGRULayer[T]) forward(input &autograd.Variable[T]) !&autograd.Variable[T] {
	if input.context != l.ctx {
		return error('bidirectional GRU: input must use the layer context')
	}
	if input.value.shape.len != 3 || input.value.shape[2] != l.input_size {
		return error('bidirectional GRU: expected [batch, sequence, ${l.input_size}] input')
	}
	forward_output := l.forward_layer.forward(input)!
	reversed_input := input.flip(1)!
	reversed_output := l.backward_layer.forward(reversed_input)!
	backward_output := reversed_output.flip(1)!
	return autograd.concatenate[T]([forward_output, backward_output], vtl.AxisData{ axis: 2 })
}

// forward_seq_first runs the bidirectional GRU on `[sequence, batch, input_size]`
// input by flipping along axis 0 for the backward direction, returning
// `[sequence, batch, hidden_size]`.
pub fn (l &BidirectionalGRULayer[T]) forward_seq_first(input &autograd.Variable[T]) !&autograd.Variable[T] {
	if input.context != l.ctx {
		return error('bidirectional GRU: input must use the layer context')
	}
	if input.value.shape.len != 3 || input.value.shape[2] != l.input_size {
		return error('bidirectional GRU: expected [sequence, batch, ${l.input_size}] input')
	}
	forward_output := l.forward_layer.forward_seq_first(input)!
	reversed_input := input.flip(0)!
	reversed_output := l.backward_layer.forward_seq_first(reversed_input)!
	backward_output := reversed_output.flip(0)!
	return autograd.concatenate[T]([forward_output, backward_output], vtl.AxisData{ axis: 2 })
}

// forward_with_state runs the bidirectional stacked GRU on `[batch, sequence, input_size]`
// input with initial state `h0` shaped `[2 * num_layers, batch, hidden_size / 2]`
// (first `num_layers` slices for the forward direction, remaining `num_layers`
// slices for the backward direction). Returns `(output, final_state)`.
pub fn (l &BidirectionalGRULayer[T]) forward_with_state(input &autograd.Variable[T], h0 &autograd.Variable[T]) !(&autograd.Variable[T], &autograd.Variable[T]) {
	if input.context != l.ctx || h0.context != l.ctx {
		return error('bidirectional GRU: input, h0, and layer must use the same autograd context')
	}
	if input.value.shape.len != 3 || input.value.shape[2] != l.input_size {
		return error('bidirectional GRU: expected [batch, sequence, ${l.input_size}] input')
	}
	batch := input.value.shape[0]
	direction_size := l.hidden_size / 2
	expected_state_shape := [2 * l.num_layers, batch, direction_size]
	if h0.value.shape != expected_state_shape {
		return error('bidirectional GRU: initial state h0 must have shape ${expected_state_shape}')
	}
	h0_forward := h0.slice([0, l.num_layers], []int{}, []int{})!
	h0_backward := h0.slice([l.num_layers, 2 * l.num_layers], []int{}, []int{})!
	forward_output, forward_final := l.forward_layer.forward_with_state(input, h0_forward)!
	reversed_input := input.flip(1)!
	reversed_output, backward_final := l.backward_layer.forward_with_state(reversed_input,
		h0_backward)!
	backward_output := reversed_output.flip(1)!
	output := autograd.concatenate[T]([forward_output, backward_output], vtl.AxisData{ axis: 2 })!
	final_state := autograd.concatenate[T]([forward_final, backward_final], vtl.AxisData{
		axis: 0
	})!
	return output, final_state
}

fn bidirectional_gru_layer_output_shape_dispatch[T](layer voidptr) []int {
	return unsafe { (&BidirectionalGRULayer[T](layer)).output_shape() }
}

fn bidirectional_gru_layer_variables_dispatch[T](layer voidptr) []voidptr {
	vars := unsafe { (&BidirectionalGRULayer[T](layer)).variables() }
	return types.variable_ptrs_to_voidptrs[T](vars)
}

fn bidirectional_gru_layer_forward_dispatch[T](layer voidptr, input voidptr) !voidptr {
	typed_input := unsafe { &autograd.Variable[T](input) }
	result := unsafe { (&BidirectionalGRULayer[T](layer)).forward(typed_input)! }
	return voidptr(result)
}
