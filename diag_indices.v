module vtl

// diag_indices returns row and column indices for the main diagonal of an
// n x n matrix, matching NumPy's `numpy.diag_indices`.
pub fn diag_indices(n int) !(&Tensor[int], &Tensor[int]) {
	return diag_indices_offset(n)
}

// diag_indices_from returns row and column indices for the main diagonal of a
// matrix with the given shape, matching NumPy's `numpy.diag_indices_from`.
pub fn diag_indices_from(shape []int) !(&Tensor[int], &Tensor[int]) {
	if shape.len != 2 {
		return error('diag_indices_from: shape must have two dimensions')
	}
	if shape[0] != shape[1] {
		return error('diag_indices_from: shape must describe a square matrix')
	}
	return diag_indices_offset(shape[0])
}

fn diag_indices_offset(n int) !(&Tensor[int], &Tensor[int]) {
	if n < 0 {
		return error('diag_indices: n must be non-negative')
	}
	mut rows := []int{}
	mut cols := []int{}
	for i in 0 .. n {
		rows << i
		cols << i
	}
	return from_1d[int](rows)!, from_1d[int](cols)!
}
