module vtl

// cumulative_trapezoid returns the cumulative trapezoidal integral of `y`
// along its last axis, with a leading zero so the result has the same shape as
// the input. This matches NumPy's `numpy.cumulative_trapezoid` with
// `initial=0` and uniform spacing `dx`.
pub fn cumulative_trapezoid(y &Tensor[f64], dx ?f64) !&Tensor[f64] {
	mut spacing := 1.0
	if v := dx {
		spacing = v
	}
	flat := y.flatten()!.to_array()
	mut result := []f64{len: flat.len}
	if flat.len == 0 {
		return from_array[f64](result, y.shape)
	}
	result[0] = 0.0
	for i in 1 .. flat.len {
		result[i] = result[i - 1] + (flat[i] + flat[i - 1]) * 0.5 * spacing
	}
	return from_array[f64](result, y.shape)
}
