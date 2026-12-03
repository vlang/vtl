module vtl

// diff_with computes the first discrete difference of a one-dimensional
// tensor, with optional `prepend` and `append` values added before and after
// the result, matching NumPy's `numpy.diff` with those arguments.
pub fn diff_with[T](t &Tensor[T], prepend ?&Tensor[T], append ?&Tensor[T]) !&Tensor[T] {
	if t.rank() != 1 {
		return error('diff_with: input must be one-dimensional')
	}
	values := t.flatten()!.to_array()
	mut out := []T{}
	if v := prepend {
		if v.rank() != 1 {
			return error('diff_with: prepend must be one-dimensional')
		}
		out << v.flatten()!.to_array()
	}
	if values.len > 1 {
		for i in 1 .. values.len {
			out << values[i] - values[i - 1]
		}
	}
	if v := append {
		if v.rank() != 1 {
			return error('diff_with: append must be one-dimensional')
		}
		out << v.flatten()!.to_array()
	}
	return from_1d[T](out)
}
