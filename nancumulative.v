module vtl

import math

// nancumsum returns the cumulative sum along the last axis, treating NaN as
// zero, matching NumPy's `numpy.nancumsum`.
pub fn nancumsum(t &Tensor[f64]) !&Tensor[f64] {
	flat := t.flatten()!.to_array()
	mut result := []f64{len: flat.len}
	mut acc := 0.0
	for i, value in flat {
		if !math.is_nan(value) {
			acc += value
		}
		result[i] = acc
	}
	return from_array[f64](result, t.shape)
}

// nancumprod returns the cumulative product along the last axis, treating NaN
// as one, matching NumPy's `numpy.nancumprod`.
pub fn nancumprod(t &Tensor[f64]) !&Tensor[f64] {
	flat := t.flatten()!.to_array()
	mut result := []f64{len: flat.len}
	mut acc := 1.0
	for i, value in flat {
		if !math.is_nan(value) {
			acc *= value
		}
		result[i] = acc
	}
	return from_array[f64](result, t.shape)
}
