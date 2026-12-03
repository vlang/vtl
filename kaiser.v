module vtl

import math

// kaiser returns the Kaiser window of length `m` with shape parameter `beta`,
// matching NumPy's `numpy.kaiser`.
pub fn kaiser(m int, beta f64) !&Tensor[f64] {
	if m <= 0 {
		return from_array[f64]([]f64{}, [0])
	}
	if m == 1 {
		return from_array[f64]([1.0], [1])
	}
	mut values := []f64{len: m}
	denominator := bessel_i0(beta)
	for i in 0 .. m {
		ratio := 2.0 * f64(i) / f64(m - 1) - 1.0
		values[i] = bessel_i0(beta * math.sqrt(1.0 - ratio * ratio)) / denominator
	}
	return from_array[f64](values, [m])
}

fn bessel_i0(x f64) f64 {
	mut sum := 1.0
	mut term := 1.0
	mut k := 1
	for k <= 50 {
		term *= (x / 2.0) * (x / 2.0) / f64(k * k)
		sum += term
		k++
	}
	return sum
}
