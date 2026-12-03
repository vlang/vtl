module vtl

// vecdot contracts the last axis of `a` and `b`, matching NumPy's
// `numpy.vecdot`. Both inputs must have the same shape; the result has the
// leading dimensions of that shape.
pub fn vecdot(a &Tensor[f64], b &Tensor[f64]) !&Tensor[f64] {
	if a.shape != b.shape {
		return error('vecdot: inputs must have the same shape')
	}
	rank := a.rank()
	if rank == 0 {
		return error('vecdot: inputs must have at least one dimension')
	}
	last := a.shape[rank - 1]
	mut out_shape := []int{}
	for dim in a.shape[..rank - 1] {
		out_shape << dim
	}
	lines := if rank == 1 { 1 } else { a.size / last }
	mut result := []f64{len: lines}
	for line in 0 .. lines {
		mut acc := 0.0
		for i in 0 .. last {
			acc += a.get_nth(line * last + i) * b.get_nth(line * last + i)
		}
		result[line] = acc
	}
	return from_array[f64](result, out_shape)
}
