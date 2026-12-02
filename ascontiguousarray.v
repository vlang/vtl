module vtl

// ascontiguousarray returns a row-major contiguous copy of `t`, matching
// NumPy's `numpy.ascontiguousarray`. Non-contiguous views are materialized with
// the same logical values.
pub fn ascontiguousarray[T](t &Tensor[T]) &Tensor[T] {
	return t.copy(.row_major)
}
