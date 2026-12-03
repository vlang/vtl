module vtl

// atleast_1d ensures a tensor has at least one dimension, matching NumPy's
// `numpy.atleast_1d`. Scalars are reshaped to [1]; other inputs are unchanged.
pub fn atleast_1d[T](t &Tensor[T]) !&Tensor[T] {
	if t.rank() == 0 {
		return t.reshape([1])
	}
	return t
}

// atleast_2d ensures a tensor has at least two dimensions, matching NumPy's
// `numpy.atleast_2d`.
pub fn atleast_2d[T](t &Tensor[T]) !&Tensor[T] {
	match t.rank() {
		0 {
			return t.reshape([1, 1])
		}
		1 {
			if t.is_row_major_contiguous() {
				return t.reshape([1, t.size])
			}
			return t.unsqueeze(axis: 0)
		}
		else {
			return t
		}
	}
}

// atleast_3d ensures a tensor has at least three dimensions, matching NumPy's
// `numpy.atleast_3d`.
pub fn atleast_3d[T](t &Tensor[T]) !&Tensor[T] {
	shape := t.shape
	match shape.len {
		0 {
			if t.is_row_major_contiguous() {
				return t.reshape([1, 1, 1])
			}
			mut r := t.unsqueeze(axis: 0)!
			r = r.unsqueeze(axis: 0)!
			return r.unsqueeze(axis: 0)
		}
		1 {
			if t.is_row_major_contiguous() {
				return t.reshape([1, shape[0], 1])
			}
			mut r := t.unsqueeze(axis: 0)!
			return r.unsqueeze(axis: 2)
		}
		2 {
			if t.is_row_major_contiguous() {
				return t.reshape([shape[0], shape[1], 1])
			}
			return t.unsqueeze(axis: 2)
		}
		else {
			return t
		}
	}
}
