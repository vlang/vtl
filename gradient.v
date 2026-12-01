module vtl

// gradient returns the one-dimensional gradient of `f` using central
// differences in the interior and one-sided differences at the boundaries,
// matching NumPy's `numpy.gradient` with a uniform sample spacing (`dx`,
// default 1).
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
