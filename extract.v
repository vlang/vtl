module vtl

// extract returns the elements of `arr` where `condition` is true, flattened
// into a one-dimensional tensor, matching NumPy's `numpy.extract`.
pub fn extract[T](condition &Tensor[bool], arr &Tensor[T]) !&Tensor[T] {
	if condition.size != arr.size {
		return error('extract: condition and arr must have the same size')
	}
	c := condition.flatten()!.to_array()
	a := arr.flatten()!.to_array()
	mut result := []T{}
	for i in 0 .. c.len {
		if c[i] {
			result << a[i]
		}
	}
	return from_1d[T](result)
}
