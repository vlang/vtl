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
			return t.reshape([1, t.size])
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
			return t.reshape([1, 1, 1])
		}
		1 {
			return t.reshape([1, 1, shape[0]])
		}
		2 {
			return t.reshape([1, shape[0], shape[1]])
		}
		else {
			return t
		}
	}
}
