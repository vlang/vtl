module layers

import vtl
import vtl.autograd
import vtl.nn.internal
import vtl.nn.gates.activation
import vtl.nn.types

// SeluLayer applies the elementwise Scaled Exponential Linear Unit (SELU) activation.
pub struct SeluLayer[T] {
	output_shape []int
}

// selu_layer creates a SELU activation layer with the given output shape.
pub fn selu_layer[T](ctx &autograd.Context[T], output_shape []int) types.Layer[T] {
	layer := &SeluLayer[T]{
		output_shape: output_shape.clone()
	}
	return types.layer[T](voidptr(layer), selu_layer_output_shape_dispatch[T],
		selu_layer_variables_dispatch[T], selu_layer_forward_dispatch[T])
}

// output_shape returns the output shape of the SELU layer.
pub fn (layer &SeluLayer[T]) output_shape() []int {
	return layer.output_shape
}

// variables returns an empty slice because SeluLayer has no trainable parameters.
pub fn (_ &SeluLayer[T]) variables() []&autograd.Variable[T] {
	return []&autograd.Variable[T]{}
}

// forward applies SELU elementwise to input and caches the autograd gate if required.
pub fn (layer &SeluLayer[T]) forward(input &autograd.Variable[T]) !&autograd.Variable[T] {
	mut output := &vtl.Tensor[T](unsafe { nil })
	$if T is f32 {
		out_f32 := selu_forward_f32(unsafe { &vtl.Tensor[f32](input.value) })!
		output = unsafe { &vtl.Tensor[T](out_f32) }
	} $else {
		output = internal.selu[T](input.value)
	}
	mut result := input.context.variable(output)
	if input.requires_grad {
		gate := activation.selu_gate[T](input.value)
		gate.cache(mut result, input)!
	}
	return result
}

fn selu_layer_output_shape_dispatch[T](layer voidptr) []int {
	return unsafe { (&SeluLayer[T](layer)).output_shape() }
}

fn selu_layer_variables_dispatch[T](layer voidptr) []voidptr {
	vars := unsafe { (&SeluLayer[T](layer)).variables() }
	return types.variable_ptrs_to_voidptrs[T](vars)
}

fn selu_layer_forward_dispatch[T](layer voidptr, input voidptr) !voidptr {
	typed_input := unsafe { &autograd.Variable[T](input) }
	result := unsafe { (&SeluLayer[T](layer)).forward(typed_input)! }
	return voidptr(result)
}
