module autograd

import vtl

// jvp computes the Jacobian-vector product of a differentiable tensor
// function at `input` along `tangent`. It evaluates each output element on a
// fresh graph, so gradients stay independent, then contracts the resulting
// Jacobian rows with the tangent.
pub fn jvp[T](f fn (&Variable[T]) !&Variable[T], input &Variable[T], tangent &vtl.Tensor[T]) !&vtl.Tensor[T] {
	input_size := input.value.size
	if input_size == 0 {
		return error('jvp: input must have at least one element')
	}
	if tangent.size != input_size {
		return error('jvp: tangent size ${tangent.size} does not match input size ${input_size}')
	}
	values := input.value.to_array()
	input_shape := input.value.shape.clone()
	mut output_size := -1
	mut results := []T{}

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
				return error('jvp: function must return at least one element')
			}
		}
		flat_output := output.reshape([output.value.size])!
		mut element := flat_output.slice([output_index])!
		element.backprop()!
		gradient := variable.grad.to_array()
		mut product := T(0)
		for i in 0 .. input_size {
			product += gradient[i] * tangent.get_nth[T](i)
		}
		results << product
	}

	return vtl.from_array(results, [output_size])
}
