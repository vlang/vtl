module autograd

import vtl

struct JacobianEvaluation[T] {
	output_shape []int
	output_size  int
	grad         []T
}

// jacobian_evaluate runs the callback on a fresh graph once and differentiates
// one flat output element. The returned shape lets the caller validate that
// every evaluation agrees on the output layout.
fn jacobian_evaluate[T](f fn (&Variable[T]) !&Variable[T], values []T, input_shape []int, output_index int) !JacobianEvaluation[T] {
	c := ctx[T]()
	variable := c.variable(vtl.from_array(values, input_shape)!, requires_grad: true)
	output := f(variable)!
	flat_output := output.reshape([output.value.size])!
	mut element := flat_output.slice([output_index])!
	element.backprop()!
	return JacobianEvaluation[T]{
		output_shape: output.value.shape.clone()
		output_size:  output.value.size
		grad:         variable.grad.to_array()
	}
}

// jacobian computes the analytic Jacobian of a differentiable tensor
// function. Row j holds the gradient of output element j with respect to all
// input elements, so the result has shape output_shape + input_shape.
//
// Each output element is evaluated on a fresh graph, which keeps gradients
// independent without requiring retained graphs or higher-order support. This
// is correct but not vectorized; callers can compose it with `vmap` for
// batched Jacobians.
pub fn jacobian[T](f fn (&Variable[T]) !&Variable[T], input &Variable[T]) !&vtl.Tensor[T] {
	input_size := input.value.size
	if input_size == 0 {
		return error('jacobian: input must have at least one element')
	}
	values := input.value.to_array()
	input_shape := input.value.shape.clone()

	// The first evaluation fixes the output layout and size; no fixed upper
	// bound is imposed on the number of output elements.
	first := jacobian_evaluate(f, values, input_shape, 0)!
	output_shape := first.output_shape
	output_size := first.output_size
	if output_size == 0 {
		return error('jacobian: function must return at least one element')
	}

	mut data := first.grad
	for output_index in 1 .. output_size {
		row := jacobian_evaluate(f, values, input_shape, output_index)!
		if row.output_shape != output_shape {
			return error('jacobian: callback changed output shape from ${output_shape} to ${row.output_shape}')
		}
		data << row.grad
	}

	mut final_shape := output_shape.clone()
	for dim in input_shape {
		final_shape << dim
	}
	return vtl.from_array(data, final_shape)
}
