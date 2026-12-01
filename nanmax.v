module vtl

import math

// nanmax returns the maximum of the non-NaN elements of `t`, matching NumPy's
// `numpy.nanmax`. An all-NaN or empty input returns NaN.
pub fn nanmax(t &Tensor[f64]) !f64 {
	mut found := false
	mut best := 0.0
	for i in 0 .. t.size {
		value := t.get_nth(i)
		if math.is_nan(value) {
			continue
		}
		if !found || value > best {
			best = value
			found = true
		}
	}
	if !found {
		return math.nan()
	}
	return best
}
