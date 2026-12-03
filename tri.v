module vtl

// tri returns a lower-triangular matrix with ones on and below the diagonal
// offset `k`, matching NumPy's `numpy.tri`. When `m` is none it defaults to
// `n`.
pub fn tri[T](n int, m ?int, k ?int) !&Tensor[T] {
	if n < 0 {
		return error('tri: n must be non-negative')
	}
	columns := n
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
