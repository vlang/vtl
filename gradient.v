module vtl

// gradient returns the one-dimensional gradient of `f` using central
// differences in the interior and one-sided differences at the boundaries.
// For two or more samples, the finite-difference scheme matches NumPy's
// `numpy.gradient` with uniform sample spacing (`dx`, default 1). NumPy rejects
// a single sample; here a single sample deliberately returns `[0.0]`, so callers
// must not rely on NumPy's input validation behavior.
pub fn gradient(f &Tensor[f64], dx ?f64) !&Tensor[f64] {
	mut spacing := 1.0
	if v := dx {
		spacing = v
	}
	flat := f.flatten()!.to_array()
	n := flat.len
	mut result := []f64{len: n}
	if n == 0 {
		return from_1d[f64](result)
	}
	if n == 1 {
		result[0] = 0.0
		return from_1d[f64](result)
	}
	result[0] = (flat[1] - flat[0]) / spacing
	result[n - 1] = (flat[n - 1] - flat[n - 2]) / spacing
	for i in 1 .. n - 1 {
		result[i] = (flat[i + 1] - flat[i - 1]) / (2.0 * spacing)
	}
	return from_1d[f64](result)
}
