module vtl

import math

// isposinf reports which elements are positive infinity, matching NumPy's
// `numpy.isposinf`.
pub fn isposinf[T](t &Tensor[T]) !&Tensor[bool] {
	return map_inf_sign[T](t, true)
}

// isneginf reports which elements are negative infinity, matching NumPy's
// `numpy.isneginf`.
pub fn isneginf[T](t &Tensor[T]) !&Tensor[bool] {
	return map_inf_sign[T](t, false)
}

fn map_inf_sign[T](t &Tensor[T], positive bool) !&Tensor[bool] {
	mut result := []bool{len: t.size}
	for i in 0 .. t.size {
		value := f64(t.get_nth(i))
		if math.is_inf(value, 0) {
			result[i] = if positive { value > 0 } else { value < 0 }
		}
	}
	return from_array[bool](result, t.shape)
}
