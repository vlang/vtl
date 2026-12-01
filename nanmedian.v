module vtl

import math

// nanmedian returns the median of the non-NaN elements of `t`, matching
// NumPy's `numpy.nanmedian`. An all-NaN input returns NaN.
pub fn nanmedian(t &Tensor[f64]) !f64 {
	mut values := []f64{}
	for i in 0 .. t.size {
		value := t.get_nth(i)
		if !math.is_nan(value) {
			values << value
		}
	}
	if values.len == 0 {
		return math.nan()
	}
	values.sort()
	mid := values.len / 2
	if values.len % 2 == 0 {
		return (values[mid - 1] + values[mid]) / 2.0
	}
	return values[mid]
}
