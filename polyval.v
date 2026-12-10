module vtl

// polyval evaluates a polynomial at every element of `x`. Coefficients are
// given in descending order of powers, matching NumPy's `numpy.polyval`.
// An empty coefficient slice evaluates to zero.
pub fn polyval(p []f64, x &Tensor[f64]) !&Tensor[f64] {
	mut result := []f64{len: x.size}
	for i in 0 .. x.size {
		mut value := 0.0
		for c in p {
			value = value * x.get_nth(i) + c
		}
		result[i] = value
	}
	return from_array[f64](result, x.shape)
}
