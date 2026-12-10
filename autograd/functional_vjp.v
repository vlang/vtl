module autograd

import vtl

// vjp computes the primal output and vector-Jacobian product (v^T J) of a
// differentiable function at `input` with respect to `cotangent`.
//
// It evaluates `f` and runs reverse-mode differentiation inside an isolated
// autograd context that is cleared on return, leaving `input.context` and
// `input.grad` untouched. Returns `(output_value, input_cotangent_grad)`.
pub fn vjp[T](f fn (&Variable[T]) !&Variable[T], input &Variable[T], cotangent &vtl.Tensor[T]) !(&vtl.Tensor[T], &vtl.Tensor[T]) {
	if input.value.size == 0 {
		return error('vjp: input must have at least one element')
	}
	mut isolated := ctx[T]()
	defer {
		isolated.clear_graph()
	}
	input_shape := input.value.shape.clone()
	variable := isolated.variable(vtl.from_array(input.value.to_array(), input_shape)!,
		requires_grad: true
	)
	output := f(variable)!
	if voidptr(output.context) != voidptr(isolated) {
		return error('functional_vjp: callback output belongs to an external autograd context')
	}
	if output.value.size == 0 {
		return error('vjp: function must return at least one element')
	}
	if cotangent.shape != output.value.shape {
		return error('vjp: cotangent shape ${cotangent.shape} does not match output shape ${output.value.shape}')
	}
	cotangent_var := isolated.variable(vtl.from_array(cotangent.to_array(), cotangent.shape.clone())!,
		requires_grad: false
	)
	weighted := output.multiply(cotangent_var)!
	mut objective := weighted.sum()!
	if objective.requires_grad {
		objective.backprop()!
	}
	return output.value.clone(), vtl.from_array(variable.grad.to_array(), input_shape)!
}

// value_and_grad evaluates a scalar-valued differentiable function `f` at
// `input` and returns `(output_value, gradient)` inside an isolated autograd
// context that is cleared on return, leaving `input.context` and `input.grad`
// untouched.
pub fn value_and_grad[T](f fn (&Variable[T]) !&Variable[T], input &Variable[T]) !(&vtl.Tensor[T], &vtl.Tensor[T]) {
	if input.value.size == 0 {
		return error('value_and_grad: input must have at least one element')
	}
	mut isolated := ctx[T]()
	defer {
		isolated.clear_graph()
	}
	input_shape := input.value.shape.clone()
	variable := isolated.variable(vtl.from_array(input.value.to_array(), input_shape)!,
		requires_grad: true
	)
	mut output := f(variable)!
	if voidptr(output.context) != voidptr(isolated) {
		return error('functional_vjp: callback output belongs to an external autograd context')
	}
	if output.value.size != 1 {
		return error('value_and_grad: function output must be a scalar (size 1), got shape ${output.value.shape}')
	}
	if output.requires_grad {
		output.backprop()!
	}
	return output.value.clone(), vtl.from_array(variable.grad.to_array(), input_shape)!
}

// grad evaluates the gradient of a scalar-valued differentiable function `f` at
// `input` in an isolated autograd context that is cleared on return.
pub fn grad[T](f fn (&Variable[T]) !&Variable[T], input &Variable[T]) !&vtl.Tensor[T] {
	_, gradient := value_and_grad[T](f, input)!
	return gradient
}
