module vtl

import math

// i0 computes the modified Bessel function of the first kind of order 0 for
// each element, matching NumPy's `numpy.i0`.
pub fn i0(t &Tensor[f64]) !&Tensor[f64] {
	mut result := []f64{len: t.size}
	for i in 0 .. t.size {
		result[i] = bessel_i0_value(t.get_nth(i))
	}
	return from_array[f64](result, t.shape)
}

fn bessel_i0_value(x f64) f64 {
	ax := if x < 0 { -x } else { x }
	mut sum := 1.0
	mut term := 1.0
	mut k := 1
	for k <= 100000 {
		term *= (ax / 2.0) * (ax / 2.0) / f64(k * k)
		if term != term || term == math.inf(1) || term == -math.inf(1) {
			return math.inf(1)
		}
		sum += term
		if term == 0.0 {
			break
		}
		k++
	}
	return sum
}
