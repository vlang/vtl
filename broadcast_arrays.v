module vtl

// broadcast_arrays broadcasts a list of arrays against each other, returning
// zero-copy views with the common broadcast shape, matching NumPy's
// `numpy.broadcast_arrays`.
pub fn broadcast_arrays[T](arrays []&Tensor[T]) ![]&Tensor[T] {
	if arrays.len == 0 {
		return []&Tensor[T]{}
	}
	mut shape := arrays[0].shape.clone()
	for array in arrays[1..] {
		shape = broadcast_shapes(shape, array.shape)!
	}
	mut result := []&Tensor[T]{len: arrays.len}
	for i, array in arrays {
		result[i] = array.broadcast_to(shape)!
	}
	return result
}
