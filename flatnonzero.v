module vtl

// flatnonzero returns the flattened indices of the true elements of
// `condition`, matching NumPy's `numpy.flatnonzero`.
pub fn flatnonzero(condition &Tensor[bool]) !&Tensor[int] {
	flat := condition.flatten()!.to_array()
	mut indices := []int{}
	for i, value in flat {
		if value {
			indices << i
		}
	}
	return from_1d[int](indices)
}
