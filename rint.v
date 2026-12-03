module vtl

// rint rounds each element to the nearest integer, using ties-to-even,
// matching NumPy's `numpy.rint`. The result keeps the input dtype.
pub fn rint[T](t &Tensor[T]) &Tensor[T] {
	return t.round_to_even()
}
