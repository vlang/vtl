module autograd

import vtl

// jacobian computes the analytic Jacobian of a differentiable tensor
// function. Row j holds the gradient of output element j with respect to all
// input elements, so the result has shape [output_size, input_size].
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
	mut data := []T{}
	mut output_size := -1

	for output_index in 0 .. 1_000_000 {
		if output_size >= 0 && output_index >= output_size {
			break
		}
		c := ctx[T]()
		variable := c.variable(vtl.from_array(values, input_shape)!, requires_grad: true)
		output := f(variable)!
		if output_size < 0 {
			output_size = output.value.size
			if output_size == 0 {
				return error('jacobian: function must return at least one element')
			}
		}
		flat_output := output.reshape([output.value.size])!
		mut element := flat_output.slice([output_index])!
		element.backprop()!
		for value in variable.grad.to_array() {
			data << value
		}
	}

	return vtl.from_array(data, [output_size, input_size])
}
