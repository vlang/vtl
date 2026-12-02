module vtl

// fill_diagonal writes `value` to the main diagonal of `a` in place, matching
// NumPy's `numpy.fill_diagonal`. For N-D tensors the diagonal follows all
// dimensions equally.
pub fn fill_diagonal[T](mut a &Tensor[T], value T) ! {
	rank := a.rank()
	if rank < 2 {
		return error('fill_diagonal: input must have at least two dimensions')
	}
	mut length := a.shape[0]
	for dimension in a.shape[1..] {
		if dimension < length {
			length = dimension
		}
	}
	for i in 0 .. length {
		index := []int{len: rank, init: i}
		a.set(index, value)
	}
}
