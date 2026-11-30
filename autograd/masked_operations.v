module autograd

import vtl

// masked_sum sums only unmasked values through a differentiable path. As in
// NumPy's MaskedArray, `true` marks a missing value. Mask positions are
// replaced with zero by `masked_fill`, which already blocks their input
// gradients, so missing values neither contribute to the result nor receive
// gradient even when their underlying payload is NaN or Inf.
//
// The mask must match the value shape exactly. An all-masked input returns
// zero and produces zero gradient for every position.
pub fn (v &Variable[T]) masked_sum(mask &vtl.Tensor[bool]) !&Variable[T] {
	if mask.shape != v.value.shape {
		return error('masked sum: mask shape ${mask.shape} does not match value shape ${v.value.shape}')
	}
	filled := v.masked_fill(mask, vtl.cast[T](0))!
	return filled.sum()!
}
