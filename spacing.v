module vtl

import math

// spacing returns the distance from each value to the next representable
// floating-point value, matching NumPy's `numpy.spacing` for f64 tensors.
pub fn spacing(t &Tensor[f64]) !&Tensor[f64] {
	mut result := []f64{len: t.size}
	for i in 0 .. t.size {
		value := t.get_nth(i)
		result[i] = if value < 0.0 {
			value - math.nextafter(value, math.inf(-1))
		} else {
			math.nextafter(value, math.inf(1)) - value
		}
	}
	return from_array[f64](result, t.shape)
}
