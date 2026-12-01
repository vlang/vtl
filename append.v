module vtl

// append returns a new one-dimensional tensor with `values` appended to a
// flattened copy of `arr`, matching NumPy's `numpy.append` (axis=None).
pub fn append[T](arr &Tensor[T], values &Tensor[T]) !&Tensor[T] {
	a := arr.flatten()!.to_array()
	v := values.flatten()!.to_array()
	mut out := []T{}
	out << a
	out << v
	return from_1d[T](out)
}
