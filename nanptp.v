module vtl

import math

// nanptp returns the peak-to-peak value of the non-NaN elements of `t`,
// matching NumPy's `numpy.nanptp`. An all-NaN or empty input returns NaN.
pub fn nanptp(t &Tensor[f64]) !f64 {
	mut found := false
	mut low := 0.0
	mut high := 0.0
	for i in 0 .. t.size {
		value := t.get_nth(i)
		if math.is_nan(value) {
			continue
		}
		if !found {
			low = value
			high = value
			found = true
			continue
		}
		if value < low {
			low = value
		}
		if value > high {
			high = value
		}
	}
	if !found {
		return math.nan()
	}
	return high - low
}
