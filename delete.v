module vtl

// delete returns a new one-dimensional tensor with the elements at `indices`
// removed from a flattened copy of `arr`, matching NumPy's `numpy.delete` for
// axis=None.
pub fn delete[T](arr &Tensor[T], indices []int) !&Tensor[T] {
	flat := arr.flatten()!.to_array()
	n := flat.len
	mut skip := []bool{len: n}
	for idx in indices {
		mut pos := idx
		if pos < 0 {
			pos += n
		}
		if pos >= 0 && pos < n {
			skip[pos] = true
		}
	}
	mut out := []T{}
	for i in 0 .. n {
		if !skip[i] {
			out << flat[i]
		}
	}
	return from_1d[T](out)
}
