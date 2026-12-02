module vtl

import math

// divmod returns elementwise floor quotient and remainder tensors, matching
// NumPy's `numpy.divmod` (which follows Python's floor-division semantics).
pub fn divmod(a &Tensor[f64], b &Tensor[f64]) !(&Tensor[f64], &Tensor[f64]) {
	shape := broadcast_shapes(a.shape, b.shape)!
	left := a.broadcast_to(shape)!
	right := b.broadcast_to(shape)!
	mut quotients := []f64{len: left.size}
	mut remainders := []f64{len: left.size}
	for i in 0 .. left.size {
		x := left.get_nth(i)
		y := right.get_nth(i)
		q := math.floor(x / y)
		quotients[i] = q
		remainders[i] = x - q * y
	}
	return from_array[f64](quotients, shape)!, from_array[f64](remainders, shape)!
}
