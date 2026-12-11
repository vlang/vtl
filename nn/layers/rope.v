module layers

import vtl
import vtl.autograd
import vtl.nn.internal
import vtl.nn.types

// RoPEConfig configures Rotary Position Embeddings (RoPE).
@[params]
pub struct RoPEConfig {
pub:
	base            f64 = 10000.0
	position_offset int
	seq_axis        int = -2
	interleaved     bool
}

fn (c RoPEConfig) to_internal() internal.RoPEConfig {
	return internal.RoPEConfig{
		base:            c.base
		position_offset: c.position_offset
		seq_axis:        c.seq_axis
		interleaved:     c.interleaved
	}
}

// apply_rope applies Rotary Position Embeddings to a raw `Tensor[T]`.
pub fn apply_rope[T](input &vtl.Tensor[T], config RoPEConfig) !&vtl.Tensor[T] {
	return internal.apply_rope[T](input, config.to_internal())
}

// apply_rope_variable applies Rotary Position Embeddings to an autograd `Variable[T]`.
pub fn apply_rope_variable[T](input &autograd.Variable[T], config RoPEConfig) !&autograd.Variable[T] {
	output := internal.apply_rope[T](input.value, config.to_internal())!
	mut result := input.context.variable(output, requires_grad: input.requires_grad)
	if result.requires_grad {
		gate := rope_gate[T](config)
		gate.cache(mut result, input)!
	}
	return result
}

// RoPELayer applies Rotary Position Embeddings across a sequence axis with a
// configurable `base` and `position_offset` for incremental KV-cache decoding.
pub struct RoPELayer[T] {
pub:
	head_dim    int
	base        f64 = 10000.0
	seq_axis    int = -2
	interleaved bool
pub mut:
	position_offset int
}

// new_rope_layer constructs a concrete `RoPELayer[T]` instance.
pub fn new_rope_layer[T](head_dim int, config RoPEConfig) !&RoPELayer[T] {
	if head_dim <= 0 || head_dim % 2 != 0 {
		return error('rope_layer: head_dim must be positive and even, got ${head_dim}')
	}
	return &RoPELayer[T]{
		head_dim:        head_dim
		base:            config.base
		position_offset: config.position_offset
		seq_axis:        config.seq_axis
		interleaved:     config.interleaved
	}
}

// rope_layer creates a type-erased `RoPELayer[T]` for `Sequential[T]` pipelines.
pub fn rope_layer[T](ctx &autograd.Context[T], head_dim int, config RoPEConfig) !types.Layer[T] {
	_ = ctx
	layer := new_rope_layer[T](head_dim, config)!
	return types.layer[T](voidptr(layer), rope_layer_output_shape_dispatch[T],
		rope_layer_variables_dispatch[T], rope_layer_forward_dispatch[T], 'RoPELayer')
}

// output_shape returns the trailing head dimension preserved by RoPE.
pub fn (layer &RoPELayer[T]) output_shape() []int {
	return [layer.head_dim]
}

// variables returns an empty list because RoPE has no trainable parameters.
pub fn (_ &RoPELayer[T]) variables() []&autograd.Variable[T] {
	return []&autograd.Variable[T]{}
}

// forward applies RoPE using `layer.position_offset`.
pub fn (layer &RoPELayer[T]) forward(input &autograd.Variable[T]) !&autograd.Variable[T] {
	return layer.forward_at(input, layer.position_offset)
}

// forward_at applies RoPE using an explicit `position_offset` for incremental decoding.
pub fn (layer &RoPELayer[T]) forward_at(input &autograd.Variable[T], position_offset int) !&autograd.Variable[T] {
	if input.value.rank() < 2 {
		return error('RoPELayer: input must have rank >= 2')
	}
	if input.value.shape[input.value.rank() - 1] != layer.head_dim {
		return error('RoPELayer: expected head_dim ${layer.head_dim}, got ${input.value.shape[input.value.rank() - 1]}')
	}
	return apply_rope_variable[T](input, RoPEConfig{
		base:            layer.base
		position_offset: position_offset
		seq_axis:        layer.seq_axis
		interleaved:     layer.interleaved
	})
}

fn rope_layer_output_shape_dispatch[T](layer voidptr) []int {
	return unsafe { (&RoPELayer[T](layer)).output_shape() }
}

fn rope_layer_variables_dispatch[T](layer voidptr) []voidptr {
	vars := unsafe { (&RoPELayer[T](layer)).variables() }
	return types.variable_ptrs_to_voidptrs[T](vars)
}

fn rope_layer_forward_dispatch[T](layer voidptr, input voidptr) !voidptr {
	typed_input := unsafe { &autograd.Variable[T](input) }
	result := unsafe { (&RoPELayer[T](layer)).forward(typed_input)! }
	return voidptr(result)
}

// RoPEGate records reverse-mode gradient rotation for RoPE.
pub struct RoPEGate[T] {
	config RoPEConfig
}

// rope_gate creates a `RoPEGate[T]` for autograd backward registration.
pub fn rope_gate[T](config RoPEConfig) &RoPEGate[T] {
	return &RoPEGate[T]{
		config: config
	}
}

// backward rotates the upstream gradient by `-theta`.
pub fn (g &RoPEGate[T]) backward(payload &autograd.Payload[T]) ![]&vtl.Tensor[T] {
	dx := internal.apply_rope_backward[T](payload.variable.grad, g.config.to_internal())!
	return [dx]
}

fn rope_gate_backward_dispatch[T](gate voidptr, payload voidptr) ![]voidptr {
	typed_payload := unsafe { &autograd.Payload[T](payload) }
	tensors := unsafe { (&RoPEGate[T](gate)).backward(typed_payload)! }
	return autograd.tensor_ptrs_to_voidptrs[T](tensors)
}

// cache registers the RoPE gate on `result` with its input parent variable.
pub fn (g &RoPEGate[T]) cache(mut result autograd.Variable[T], args ...autograd.CacheParam) ! {
	if args.len != 1 {
		return error('RoPEGate.cache: expected 1 variable argument')
	}
	match args[0] {
		autograd.Variable[T] {
			autograd.register[T]('RoPE', voidptr(g), rope_gate_backward_dispatch[T], result,
				[args[0]])!
		}
		else {
			return error('RoPEGate.cache: argument 0 must be a Variable')
		}
	}
}
