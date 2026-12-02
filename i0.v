module vtl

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
