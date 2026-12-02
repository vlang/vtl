module vtl

// cummax returns the cumulative maximum along the last axis, matching
// NumPy's `numpy.maximum.accumulate`.
pub fn cummax[T](t &Tensor[T]) !&Tensor[T] {
	flat := t.flatten()!.to_array()
	if flat.len == 0 {
		return from_array[T](flat, t.shape)
	}
	mut result := []T{len: flat.len}
	result[0] = flat[0]
	for i in 1 .. flat.len {
		result[i] = if flat[i] > result[i - 1] { flat[i] } else { result[i - 1] }
	}
	return from_array[T](result, t.shape)
}

// cummin returns the cumulative minimum along the last axis, matching
// NumPy's `numpy.minimum.accumulate`.
pub fn cummin[T](t &Tensor[T]) !&Tensor[T] {
	flat := t.flatten()!.to_array()
	if flat.len == 0 {
		return from_array[T](flat, t.shape)
	}
	mut result := []T{len: flat.len}
	result[0] = flat[0]
	for i in 1 .. flat.len {
		result[i] = if flat[i] < result[i - 1] { flat[i] } else { result[i - 1] }
	}
	return from_array[T](result, t.shape)
}
