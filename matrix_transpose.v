module vtl

// matrix_transpose transposes the last two axes of a tensor, matching NumPy's
// `numpy.matrix_transpose`. Inputs must have at least two dimensions.
pub fn matrix_transpose[T](t &Tensor[T]) !&Tensor[T] {
	rank := t.rank()
	if rank < 2 {
		return error('matrix_transpose: input must have at least two dimensions')
	}
	return t.swapaxes(rank - 2, rank - 1)
}
