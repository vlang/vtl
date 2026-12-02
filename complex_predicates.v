module vtl

import math.complex

// complex_is_real reports whether each complex element has a zero imaginary
// part, matching NumPy's `numpy.isreal` for complex tensors.
pub fn complex_is_real(input &Tensor[complex.Complex]) !&Tensor[bool] {
	mut result := []bool{len: input.size}
	for i in 0 .. input.size {
		result[i] = input.get_nth(i).im == 0.0
	}
	return from_array[bool](result, input.shape)
}

// complex_is_complex reports whether each element has a nonzero imaginary
// part, matching NumPy's `numpy.iscomplex` for complex tensors.
pub fn complex_is_complex(input &Tensor[complex.Complex]) !&Tensor[bool] {
	mut result := []bool{len: input.size}
	for i in 0 .. input.size {
		result[i] = input.get_nth(i).im != 0.0
	}
	return from_array[bool](result, input.shape)
}
