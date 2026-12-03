module vtl

// inner returns the inner product of two one-dimensional tensors, matching
// NumPy's `numpy.inner` for vector inputs.
pub fn inner(a &Tensor[f64], b &Tensor[f64]) !f64 {
	if a.rank() != 1 || b.rank() != 1 {
		return error('inner: inputs must be one-dimensional')
	}
	if a.size != b.size {
		return error('inner: inputs must have the same length')
	}
	mut result := 0.0
	for i in 0 .. a.size {
		result += a.get_nth(i) * b.get_nth(i)
	}
	return result
}
