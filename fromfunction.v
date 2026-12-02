module vtl

// fromfunction constructs a tensor by calling `f` with per-axis coordinate
// arrays broadcast to `shape`, matching NumPy's `numpy.fromfunction`.
pub fn fromfunction[T](f fn (coords []&Tensor[int]) !&Tensor[T], shape []int) !&Tensor[T] {
	coords := indices_sparse(shape, TensorData{})!
	result := f(coords)!
	if result.shape.len != shape.len || result.shape != shape {
		return error('fromfunction: callback result shape must match the requested shape')
	}
	return result
}
