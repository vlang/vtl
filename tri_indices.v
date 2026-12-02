module vtl

// tril_indices returns row and column indices for the lower triangle of an
// n x n matrix with the given diagonal offset, matching NumPy's
// `numpy.tril_indices`.
pub fn tril_indices(n int, k ?int) !(&Tensor[int], &Tensor[int]) {
	return triangle_indices(n, k, true)
}

// triu_indices returns row and column indices for the upper triangle of an
// n x n matrix with the given diagonal offset, matching NumPy's
// `numpy.triu_indices`.
pub fn triu_indices(n int, k ?int) !(&Tensor[int], &Tensor[int]) {
	return triangle_indices(n, k, false)
}

fn triangle_indices(n int, k ?int, lower bool) !(&Tensor[int], &Tensor[int]) {
	if n < 0 {
		return error('tri_indices: n must be non-negative')
	}
	mut offset := 0
	if v := k {
		offset = v
	}
	mut rows := []int{}
	mut cols := []int{}
	for i in 0 .. n {
		for j in 0 .. n {
			include := if lower { j <= i + offset } else { j >= i + offset }
			if include {
				rows << i
				cols << j
			}
		}
	}
	return from_1d[int](rows)!, from_1d[int](cols)!
}
