module vtl

import math

// nansum returns the sum of the non-NaN elements of `t`, matching NumPy's
// `numpy.nansum`. An all-NaN or empty input sums to zero.
pub fn nansum(t &Tensor[f64]) !f64 {
	mut sum := 0.0
	for i in 0 .. t.size {
		value := t.get_nth(i)
		if !math.is_nan(value) {
			sum += value
		}
	}
	return sum
}
