module vtl

// flipud returns a copy of `t` with the first axis reversed, matching NumPy's
// `numpy.flipud`. One-dimensional input is reversed in place of axis 0.
pub fn flipud[T](t &Tensor[T]) !&Tensor[T] {
	return t.flip(0)
}
