module vtl

import math

// nanprod returns the product of the non-NaN elements of `t`, matching NumPy's
// `numpy.nanprod`. An all-NaN or empty input returns 1.
pub fn nanprod(t &Tensor[f64]) !f64 {
	mut product := 1.0
	for i in 0 .. t.size {
		value := t.get_nth(i)
		if !math.is_nan(value) {
			product *= value
		}
	}
	return product
}
