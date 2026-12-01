module vtl

// insert returns a new one-dimensional tensor with `values` inserted into a
// flattened copy of `arr` before position `index`, matching NumPy's
// `numpy.insert` for a scalar index (axis=None).
pub fn insert[T](arr &Tensor[T], index int, values &Tensor[T]) !&Tensor[T] {
	flat := arr.flatten()!.to_array()
	n := flat.len
	mut pos := index
	if pos < 0 {
		pos += n
	}
	if pos < 0 {
		pos = 0
	}
	if pos > n {
		pos = n
	}
	vals := values.flatten()!.to_array()
	mut out := []T{}
	out << flat[..pos]
	out << vals
	out << flat[pos..]
	return from_1d[T](out)
}
