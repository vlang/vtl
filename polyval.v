module vtl

// polyval evaluates a polynomial at every element of `x`. Coefficients are
// given in descending order of powers, matching NumPy's `numpy.polyval`.
// An empty coefficient slice evaluates to zero.
@[direct_array_access]
pub fn polyval(p []f64, x &Tensor[f64]) !&Tensor[f64] {
	mut result := []f64{len: x.size}
	if p.len == 0 || x.size == 0 {
		return from_array[f64](result, x.shape)
	}
	p0 := p[0]
	if x.is_row_major_contiguous() && x.data.data.len == x.size {
		src := x.data.data
		for i in 0 .. x.size {
			xi := src[i]
			mut value := p0
			for j := 1; j < p.len; j++ {
				value = value * xi + p[j]
			}
			result[i] = value
		}
		return from_array[f64](result, x.shape)
	}
	for i in 0 .. x.size {
		xi := x.get_nth(i)
		mut value := p0
		for j := 1; j < p.len; j++ {
			value = value * xi + p[j]
		}
		result[i] = value
	}
	return from_array[f64](result, x.shape)
}
