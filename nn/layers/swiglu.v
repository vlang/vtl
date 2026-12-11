module layers

import vtl
import vtl.autograd
import vtl.nn.internal
import vtl.nn.types

// SwiGLUConfig configures optional projection biases on `SwiGLULayer`.
@[params]
pub struct SwiGLUConfig {
pub:
	bias bool
}

// SwiGLULayer implements the gated MLP block `down(silu(gate(x)) * up(x))`
// used in LLaMA, Mistral, and Qwen transformer architectures.
pub struct SwiGLULayer[T] {
pub:
	embed_dim  int
	hidden_dim int
	has_bias   bool
pub mut:
	w_gate &autograd.Variable[T] = unsafe { nil }
	w_up   &autograd.Variable[T] = unsafe { nil }
	w_down &autograd.Variable[T] = unsafe { nil }
	b_gate &autograd.Variable[T] = unsafe { nil }
	b_up   &autograd.Variable[T] = unsafe { nil }
	b_down &autograd.Variable[T] = unsafe { nil }
}

// new_swiglu_layer constructs a concrete `SwiGLULayer[T]` with Kaiming-initialized projections.
pub fn new_swiglu_layer[T](ctx &autograd.Context[T], embed_dim int, hidden_dim int, config SwiGLUConfig) &SwiGLULayer[T] {
	w_gate := ctx.variable(internal.kaiming_normal[T]([hidden_dim, embed_dim]))
	w_up := ctx.variable(internal.kaiming_normal[T]([hidden_dim, embed_dim]))
	w_down := ctx.variable(internal.kaiming_normal[T]([embed_dim, hidden_dim]))
	b_gate := if config.bias {
		ctx.variable(vtl.zeros[T]([1, hidden_dim]))
	} else {
		unsafe { &autograd.Variable[T](nil) }
	}
	b_up := if config.bias {
		ctx.variable(vtl.zeros[T]([1, hidden_dim]))
	} else {
		unsafe { &autograd.Variable[T](nil) }
	}
	b_down := if config.bias {
		ctx.variable(vtl.zeros[T]([1, embed_dim]))
	} else {
		unsafe { &autograd.Variable[T](nil) }
	}
	return &SwiGLULayer[T]{
		embed_dim:  embed_dim
		hidden_dim: hidden_dim
		has_bias:   config.bias
		w_gate:     w_gate
		w_up:       w_up
		w_down:     w_down
		b_gate:     b_gate
		b_up:       b_up
		b_down:     b_down
	}
}

// swiglu_layer creates a type-erased `SwiGLULayer[T]` for `Sequential[T]` models.
pub fn swiglu_layer[T](ctx &autograd.Context[T], embed_dim int, hidden_dim int, config SwiGLUConfig) types.Layer[T] {
	layer := new_swiglu_layer[T](ctx, embed_dim, hidden_dim, config)
	return types.layer[T](voidptr(layer), swiglu_layer_output_shape_dispatch[T],
		swiglu_layer_variables_dispatch[T], swiglu_layer_forward_dispatch[T], 'SwiGLULayer')
}

// output_shape returns `[embed_dim]`.
pub fn (layer &SwiGLULayer[T]) output_shape() []int {
	return [layer.embed_dim]
}

// variables returns all trainable projection weights (and optional biases).
pub fn (layer &SwiGLULayer[T]) variables() []&autograd.Variable[T] {
	if layer.has_bias {
		return [layer.w_gate, layer.w_up, layer.w_down, layer.b_gate, layer.b_up, layer.b_down]
	}
	return [layer.w_gate, layer.w_up, layer.w_down]
}

// forward computes `down(silu(gate(x)) * up(x))` and registers the autograd gate.
pub fn (layer &SwiGLULayer[T]) forward(input &autograd.Variable[T]) !&autograd.Variable[T] {
	bg := if layer.has_bias { layer.b_gate.value } else { unsafe { &vtl.Tensor[T](nil) } }
	bu := if layer.has_bias { layer.b_up.value } else { unsafe { &vtl.Tensor[T](nil) } }
	bd := if layer.has_bias { layer.b_down.value } else { unsafe { &vtl.Tensor[T](nil) } }
	cached := internal.swiglu_forward[T](input.value, layer.w_gate.value, layer.w_up.value,
		layer.w_down.value, bg, bu, bd)!
	needs_grad := input.requires_grad || layer.w_gate.requires_grad || layer.w_up.requires_grad
		|| layer.w_down.requires_grad || (layer.has_bias
		&& (layer.b_gate.requires_grad || layer.b_up.requires_grad || layer.b_down.requires_grad))
	mut result := input.context.variable(cached.output, requires_grad: needs_grad)
	if needs_grad {
		gate := swiglu_gate[T](input.value, layer.w_gate.value, layer.w_up.value, layer.w_down.value,
			cached.gate_pre, cached.up_val, layer.has_bias)
		if layer.has_bias {
			gate.cache(mut result, input, layer.w_gate, layer.w_up, layer.w_down, layer.b_gate,
				layer.b_up, layer.b_down)!
		} else {
			gate.cache(mut result, input, layer.w_gate, layer.w_up, layer.w_down)!
		}
	}
	return result
}

fn swiglu_layer_output_shape_dispatch[T](layer voidptr) []int {
	return unsafe { (&SwiGLULayer[T](layer)).output_shape() }
}

fn swiglu_layer_variables_dispatch[T](layer voidptr) []voidptr {
	vars := unsafe { (&SwiGLULayer[T](layer)).variables() }
	return types.variable_ptrs_to_voidptrs[T](vars)
}

fn swiglu_layer_forward_dispatch[T](layer voidptr, input voidptr) !voidptr {
	typed_input := unsafe { &autograd.Variable[T](input) }
	result := unsafe { (&SwiGLULayer[T](layer)).forward(typed_input)! }
	return voidptr(result)
}

// SwiGLUGate stores forward activations needed for reverse-mode SwiGLU differentiation.
pub struct SwiGLUGate[T] {
	input    &vtl.Tensor[T] = unsafe { nil }
	w_gate   &vtl.Tensor[T] = unsafe { nil }
	w_up     &vtl.Tensor[T] = unsafe { nil }
	w_down   &vtl.Tensor[T] = unsafe { nil }
	gate_pre &vtl.Tensor[T] = unsafe { nil }
	up_val   &vtl.Tensor[T] = unsafe { nil }
	has_bias bool
}

// swiglu_gate creates a `SwiGLUGate[T]`.
pub fn swiglu_gate[T](input &vtl.Tensor[T], w_gate &vtl.Tensor[T], w_up &vtl.Tensor[T], w_down &vtl.Tensor[T], gate_pre &vtl.Tensor[T], up_val &vtl.Tensor[T], has_bias bool) &SwiGLUGate[T] {
	return &SwiGLUGate[T]{
		input:    input
		w_gate:   w_gate
		w_up:     w_up
		w_down:   w_down
		gate_pre: gate_pre
		up_val:   up_val
		has_bias: has_bias
	}
}

// backward returns gradients for `[input, w_gate, w_up, w_down]` (and optional biases).
pub fn (g &SwiGLUGate[T]) backward(payload &autograd.Payload[T]) ![]&vtl.Tensor[T] {
	return internal.swiglu_backward[T](payload.variable.grad, g.input, g.w_gate, g.w_up,
		g.w_down, g.gate_pre, g.up_val, g.has_bias)
}

fn swiglu_gate_backward_dispatch[T](gate voidptr, payload voidptr) ![]voidptr {
	typed_payload := unsafe { &autograd.Payload[T](payload) }
	tensors := unsafe { (&SwiGLUGate[T](gate)).backward(typed_payload)! }
	return autograd.tensor_ptrs_to_voidptrs[T](tensors)
}

// cache registers the SwiGLU gate parents on `result`.
pub fn (g &SwiGLUGate[T]) cache(mut result autograd.Variable[T], args ...autograd.CacheParam) ! {
	expected := if g.has_bias { 7 } else { 4 }
	if args.len != expected {
		return error('SwiGLUGate.cache: expected ${expected} variable arguments')
	}
	mut parents := []&autograd.Variable[T]{cap: expected}
	for idx, arg in args {
		match arg {
			autograd.Variable[T] { parents << arg }
			else { return error('SwiGLUGate.cache: argument ${idx} must be a Variable') }
		}
	}
	autograd.register[T]('SwiGLU', voidptr(g), swiglu_gate_backward_dispatch[T], result,
		parents)!
}
