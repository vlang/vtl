module vtl

import math

// nanvar returns the variance of the non-NaN elements of `t`, matching
// NumPy's `numpy.nanvar`. `ddof` defaults to 0. Inputs with too few non-NaN
// values return NaN.
pub fn nanvar(t &Tensor[f64], ddof ?int) !f64 {
	mut offset := 0
	if v := ddof {
		offset = v
	}
	mut values := []f64{}
	for i in 0 .. t.size {
		value := t.get_nth(i)
		if !math.is_nan(value) {
			values << value
		}
	}
	n := values.len
	if n <= offset {
		return math.nan()
	}
	mut mean := 0.0
	for v in values {
		mean += v
	}
	mean /= f64(n)
	mut variance := 0.0
	for v in values {
		variance += (v - mean) * (v - mean)
	}
	return variance / f64(n - offset)
}
