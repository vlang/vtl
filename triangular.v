module vtl

// TriangularOptions selects the diagonal offset for triangular matrix helpers.
@[params]
pub struct TriangularOptions {
pub:
	k int
}

// tril returns a copy with entries above the k-th diagonal of each trailing
// matrix set to zero. Inputs must have at least two dimensions.
pub fn tril[T](input &Tensor[T], options TriangularOptions) !&Tensor[T] {
	return triangular_copy[T](input, options.k, true)
}

// triu returns a copy with entries below the k-th diagonal of each trailing
// matrix set to zero. Inputs must have at least two dimensions.
pub fn triu[T](input &Tensor[T], options TriangularOptions) !&Tensor[T] {
	return triangular_copy[T](input, options.k, false)
}

fn triangular_copy[T](input &Tensor[T], k int, lower bool) !&Tensor[T] {
	if input.rank() < 2 {
		return error('triangular matrix operation requires an input with rank at least 2')
	}
	mut result := input.copy(.row_major)
	mut index := []int{len: input.rank()}
	for flat_index in 0 .. input.size {
		decode_triangular_index(flat_index, input.shape, mut index)
		diagonal_offset := index[index.len - 1] - index[index.len - 2]
		if (lower && diagonal_offset > k) || (!lower && diagonal_offset < k) {
			result.set(index, cast[T](0))
		}
	}
	return result
}

fn decode_triangular_index(flat_index int, shape []int, mut index []int) {
	mut remainder := flat_index
	for axis := shape.len - 1; axis >= 0; axis-- {
		index[axis] = remainder % shape[axis]
		remainder /= shape[axis]
	}
}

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

// tri returns a lower-triangular matrix with ones on and below the diagonal
// offset `k`, matching NumPy's `numpy.tri`. When `m` is none it defaults to
// `n`.
pub fn tri[T](n int, m ?int, k ?int) !&Tensor[T] {
	if n < 0 {
		return error('tri: n must be non-negative')
	}
	mut columns := n
	if v := m {
		columns = v
	}
	if columns < 0 {
		return error('tri: m must be non-negative')
	}
	mut offset := 0
	if v := k {
		offset = v
	}
	mut result := empty[T]([n, columns])
	for i in 0 .. n {
		for j in 0 .. columns {
			if j <= i + offset {
				result.set([i, j], cast[T](1))
			}
		}
	}
	return result
}
