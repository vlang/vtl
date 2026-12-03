module vtl

// diagflat returns a two-dimensional tensor with the flattened elements of
// `v` on the diagonal offset by `k`, matching NumPy's `numpy.diagflat`.
pub fn diagflat[T](v &Tensor[T], k ?int) !&Tensor[T] {
	values := v.flatten()!.to_array()
	offset := 0
	if x := k {
		offset = x
	}
	abs_offset := if offset < 0 { -offset } else { offset }
	n := values.len + abs_offset
	mut result := empty[T]([n, n])
	for i, value in values {
		row := i
		col := i + offset
		if offset < 0 {
			row = i - offset
			col = i
		}
		result.set([row, col], value)
	}
	return result
}
