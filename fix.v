module vtl

// fix rounds each element toward zero to the nearest integer, matching
// NumPy's `numpy.fix`. The result keeps the input dtype.
pub fn fix[T](t &Tensor[T]) &Tensor[T] {
	return t.trunc()
}
