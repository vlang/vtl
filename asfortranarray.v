module vtl

// asfortranarray returns a column-major contiguous copy of `t`, matching
// NumPy's `numpy.asfortranarray`.
pub fn asfortranarray[T](t &Tensor[T]) &Tensor[T] {
	return t.copy(.col_major)
}
