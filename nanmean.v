module vtl

import math

// nanmean returns the arithmetic mean of the non-NaN elements of `t`,
// matching NumPy's `numpy.nanmean`. An all-NaN input returns NaN.
pub fn nanmean(t &Tensor[f64]) !f64 {
	mut sum := 0.0
	mut count := 0
	for i in 0 .. t.size {
		value := t.get_nth(i)
		if !math.is_nan(value) {
			sum += value
			count++
		}
	}
	if count == 0 {
		return math.nan()
	}
	return sum / f64(count)
}
