module vtl

// fliplr returns a copy of `t` with the second axis reversed, matching NumPy's
// `numpy.fliplr`. It requires a tensor with at least two dimensions.
pub fn fliplr[T](t &Tensor[T]) !&Tensor[T] {
	if t.rank() < 2 {
		return error('fliplr: input must have at least two dimensions')
	}
	return t.flip(1)
}
