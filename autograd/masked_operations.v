module autograd

import vtl

fn masked_broadcast_mask(mask &vtl.Tensor[bool], shape []int, name string) !&vtl.Tensor[bool] {
	broadcast := mask.broadcast_to(shape) or {
		return error('${name}: mask shape ${mask.shape} does not broadcast to value shape ${shape}')
	}
	return broadcast
}

// masked_sum sums only unmasked values through a differentiable path. As in
// NumPy's MaskedArray, `true` marks a missing value. Mask positions are
// replaced with zero by `masked_fill`, which already blocks their input
// gradients, so missing values neither contribute to the result nor receive
// gradient even when their underlying payload is NaN or Inf.
//
// The mask is broadcast to the value shape following NumPy rules. An
// all-masked input returns zero and produces zero gradient for every position.
pub fn (v &Variable[T]) masked_sum(mask &vtl.Tensor[bool]) !&Variable[T] {
	broadcast := masked_broadcast_mask(mask, v.value.shape, 'masked sum')!
	filled := v.masked_fill(broadcast, vtl.cast[T](0))!
	return filled.sum()!
}

// masked_mean averages only unmasked values through a differentiable path.
// The mask is broadcast to the value shape, and at least one value must be
// unmasked. The divisor is a constant, so gradients flow only through the
// retained values.
pub fn (v &Variable[T]) masked_mean(mask &vtl.Tensor[bool]) !&Variable[T] {
	broadcast := masked_broadcast_mask(mask, v.value.shape, 'masked mean')!
	mut unmasked := 0
	for index in 0 .. broadcast.size {
		if !broadcast.get_nth[bool](index) {
			unmasked++
		}
	}
	if unmasked == 0 {
		return error('masked mean: at least one value must be unmasked')
	}
	filled := v.masked_fill(broadcast, vtl.cast[T](0))!
	summed := filled.sum()!
	scale := vtl.full[T](summed.value.shape, vtl.cast[T](unmasked))
	constant := variable[T](v.context, scale, requires_grad: false)
	return summed.divide(constant)!
}

// masked_mse returns the mean squared difference between prediction and target
// over unmasked positions. The mask is broadcast to the shared value shape.
pub fn masked_mse[T](prediction &Variable[T], target &Variable[T], mask &vtl.Tensor[bool]) !&Variable[T] {
	if prediction.value.shape != target.value.shape {
		return error('masked mse: prediction and target shapes must match')
	}
	broadcast := masked_broadcast_mask(mask, prediction.value.shape, 'masked mse')!
	masked_prediction := prediction.masked_fill(broadcast, vtl.cast[T](0))!
	masked_target := target.masked_fill(broadcast, vtl.cast[T](0))!
	difference := masked_prediction.subtract(masked_target)!
	squared := difference.multiply(difference)!
	return squared.masked_mean(broadcast)!
}
