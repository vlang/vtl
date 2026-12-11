module internal

import math
import vsl.float.float32 as vsl_f32
import vsl.float.float64 as vsl_f64
import vtl

// tanh squashes a real-valued number to the range [-1, 1]

// tanh exposes this operation as part of the public API.

// tanh exposes this operation as part of the public API.
@[inline]
pub fn tanh[T](x &vtl.Tensor[T]) &vtl.Tensor[T] {
	return x.tanh()
}

// deriv_tanh computes the derivative of tanh

// deriv_tanh exposes this operation as part of the public API.

// deriv_tanh exposes this operation as part of the public API.
@[direct_array_access]
pub fn deriv_tanh[T](gradient &vtl.Tensor[T], cached &vtl.Tensor[T]) !&vtl.Tensor[T] {
	if can_flat_activation_backward[T](gradient, cached) {
		mut result := vtl.tensor_like[T](gradient)
		for i in 0 .. gradient.size {
			value := cached.data.data[i]
			result.data.data[i] = gradient.data.data[i] * (vtl.cast[T](1) - value * value)
		}
		return result
	}
	return gradient.nmap([cached], fn [T](vals []T, i []int) T {
		// vals[0] = upstream gradient, vals[1] = cached tanh output
		return vals[0] * (vtl.cast[T](1) - vals[1] * vals[1])
	})
}

// sigmoid takes a real-valued number and squashes it to the range [0, 1]

// sigmoid exposes this operation as part of the public API.

// sigmoid exposes this operation as part of the public API.
@[inline]
pub fn sigmoid[T](x &vtl.Tensor[T]) &vtl.Tensor[T] {
	// sigmoid = 1 / (1 + exp(-x)); dense f64/f32 use the vectorized kernel.
	return x.sigmoid()
}

// deriv_sigmoid computes the derivative of sigmoid
// sigmoid'(x) = sigmoid(x) * (1 - sigmoid(x))
// The gate caches the sigmoid output, so vals[1] = sigmoid(x).

@[inline]
fn stable_sigmoid(x f64) f64 {
	return if x >= 0 {
		1.0 / (1.0 + math.exp(-x))
	} else {
		exp_x := math.exp(x)
		exp_x / (1.0 + exp_x)
	}
}

// deriv_sigmoid exposes this operation as part of the public API.

// deriv_sigmoid exposes this operation as part of the public API.
@[direct_array_access]
pub fn deriv_sigmoid[T](gradient &vtl.Tensor[T], cached &vtl.Tensor[T]) !&vtl.Tensor[T] {
	if can_flat_activation_backward[T](gradient, cached) {
		mut result := vtl.tensor_like[T](gradient)
		for i in 0 .. gradient.size {
			value := cached.data.data[i]
			result.data.data[i] = gradient.data.data[i] * value * (vtl.cast[T](1) - value)
		}
		return result
	}
	return gradient.nmap([cached], fn [T](vals []T, i []int) T {
		// vals[0] = upstream gradient, vals[1] = cached sigmoid(x) output
		return vals[0] * vals[1] * (vtl.cast[T](1) - vals[1])
	})
}

fn can_flat_activation_backward[T](gradient &vtl.Tensor[T], cached &vtl.Tensor[T]) bool {
	return gradient.shape == cached.shape && gradient.is_row_major_contiguous()
		&& cached.is_row_major_contiguous() && gradient.data.data.len == gradient.size
		&& cached.data.data.len == cached.size
}

// relu activation function

// relu exposes this operation as part of the public API.

// relu exposes this operation as part of the public API.
@[inline]
pub fn relu[T](x &vtl.Tensor[T]) &vtl.Tensor[T] {
	return x.map_values(fn [T](val T) T {
		if val < 0 {
			return vtl.cast[T](0)
		}
		return val
	})
}

// deriv_relu computes the derivate of relu

// deriv_relu exposes this operation as part of the public API.

// deriv_relu exposes this operation as part of the public API.
@[direct_array_access]
pub fn deriv_relu[T](gradient &vtl.Tensor[T], cached &vtl.Tensor[T]) !&vtl.Tensor[T] {
	if can_flat_activation_backward[T](gradient, cached) {
		mut result := vtl.tensor_like[T](gradient)
		for i in 0 .. gradient.size {
			result.data.data[i] = if cached.data.data[i] < 0 {
				vtl.cast[T](0)
			} else {
				gradient.data.data[i]
			}
		}
		return result
	}
	return gradient.nmap([cached], fn [T](vals []T, i []int) T {
		// vals[0] = upstream gradient, vals[1] = cached pre-activation value
		// Pass gradient through where pre-activation was positive; zero otherwise.
		if vals[1] < 0 {
			return vtl.cast[T](0)
		}
		return vals[0]
	})
}

// leaky_relu activation function

// leaky_relu exposes this operation as part of the public API.

// leaky_relu exposes this operation as part of the public API.
@[inline]
pub fn leaky_relu[T](x &vtl.Tensor[T], alpha T) &vtl.Tensor[T] {
	return x.map_values(fn [alpha] [T](val T) T {
		if val < 0 {
			return alpha * val
		}
		return val
	})
}

// deriv_leaky_relu computes the derivative of leaky_relu

// deriv_leaky_relu exposes this operation as part of the public API.

// deriv_leaky_relu exposes this operation as part of the public API.
@[direct_array_access]
pub fn deriv_leaky_relu[T](gradient &vtl.Tensor[T], cached &vtl.Tensor[T], alpha T) !&vtl.Tensor[T] {
	if can_flat_activation_backward[T](gradient, cached) {
		mut result := vtl.tensor_like[T](gradient)
		for i in 0 .. gradient.size {
			result.data.data[i] = if cached.data.data[i] < 0 {
				alpha * gradient.data.data[i]
			} else {
				gradient.data.data[i]
			}
		}
		return result
	}
	return gradient.nmap([cached], fn [alpha] [T](vals []T, i []int) T {
		// vals[0] = upstream gradient, vals[1] = cached pre-activation value
		// B6 fix: compare cached (vals[1]), scale upstream grad (vals[0])
		if vals[1] < 0 {
			return alpha * vals[0]
		}
		return vals[0]
	})
}

// elu activation function

// elu exposes this operation as part of the public API.

// elu exposes this operation as part of the public API.
@[inline]
pub fn elu[T](x &vtl.Tensor[T], alpha T) &vtl.Tensor[T] {
	return x.map_values(fn [alpha] [T](val T) T {
		if val < 0 {
			return alpha * (vtl.cast[T](math.exp(vtl.cast[f64](val))) - vtl.cast[T](1))
		}
		return val
	})
}

// deriv_elu computes the derivative of elu
// For x >= 0: d/dx = 1  → upstream * 1
// For x <  0: d/dx = alpha * exp(x) = elu(x) + alpha = cached + alpha

// deriv_elu exposes this operation as part of the public API.

// deriv_elu exposes this operation as part of the public API.
@[inline]
pub fn deriv_elu[T](gradient &vtl.Tensor[T], cached &vtl.Tensor[T], alpha T) !&vtl.Tensor[T] {
	return gradient.nmap([cached], fn [alpha] [T](vals []T, i []int) T {
		// vals[0] = upstream gradient, vals[1] = cached pre-activation value
		// B7 fix: compare cached (vals[1]), apply correct derivative
		if vals[1] < 0 {
			return vals[0] * (vals[1] + alpha)
		}
		return vals[0]
	})
}

// gelu applies the Gaussian Error Linear Unit activation.
// GELU(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))

// gelu exposes this operation as part of the public API.

// gelu exposes this operation as part of the public API.
@[inline]
pub fn gelu[T](x &vtl.Tensor[T]) &vtl.Tensor[T] {
	return x.map_values(fn [T](val T) T {
		value := vtl.cast[f64](val)
		tanh_arg := 0.7978845608028654 * (value + 0.044715 * value * value * value)
		return vtl.cast[T](0.5 * value * (1.0 + math.tanh(tanh_arg)))
	})
}

// deriv_gelu computes the derivative of GELU.
// d/dx GELU(x) = 0.5 * (1 + tanh(z)) + 0.5 * x * sech^2(z) * dz/dx
// where z = sqrt(2/pi) * (x + 0.044715 * x^3)
// and dz/dx = sqrt(2/pi) * (1 + 3 * 0.044715 * x^2)

@[inline]
fn gelu_derivative(x f64) f64 {
	z := 0.7978845608028654 * (x + 0.044715 * x * x * x)
	tanh_z := math.tanh(z)
	dz_dx := 0.7978845608028654 * (1.0 + 3.0 * 0.044715 * x * x)
	return 0.5 * (1.0 + tanh_z + x * (1.0 - tanh_z * tanh_z) * dz_dx)
}

// deriv_gelu exposes this operation as part of the public API.

// deriv_gelu exposes this operation as part of the public API.
@[direct_array_access]
pub fn deriv_gelu[T](gradient &vtl.Tensor[T], cached &vtl.Tensor[T]) !&vtl.Tensor[T] {
	if can_flat_activation_backward[T](gradient, cached) {
		mut result := vtl.tensor_like[T](gradient)
		for i in 0 .. gradient.size {
			x := vtl.cast[f64](cached.data.data[i])
			result.data.data[i] = gradient.data.data[i] * vtl.cast[T](gelu_derivative(x))
		}
		return result
	}
	return gradient.nmap([cached], fn [T](vals []T, i []int) T {
		x := vtl.cast[f64](vals[1])
		return vals[0] * vtl.cast[T](gelu_derivative(x))
	})
}

// swish applies the Swish activation: x * sigmoid(beta * x), beta=1.

// swish exposes this operation as part of the public API.

// swish exposes this operation as part of the public API.
@[inline]
pub fn swish[T](x &vtl.Tensor[T]) &vtl.Tensor[T] {
	return x.map_values(fn [T](val T) T {
		one := vtl.cast[T](1)
		exp_neg := vtl.cast[T](math.exp(-vtl.cast[f64](val)))
		sig := one / (one + exp_neg)
		return val * sig
	})
}

// deriv_swish computes the derivative of Swish(x) = x * sigmoid(x).
// d/dx Swish = sigmoid(x) + x * sigmoid(x) * (1 - sigmoid(x))
//            = sigmoid(x) * (1 + x * (1 - sigmoid(x)))

// deriv_swish exposes this operation as part of the public API.

// deriv_swish exposes this operation as part of the public API.
@[inline]
pub fn deriv_swish[T](gradient &vtl.Tensor[T], cached &vtl.Tensor[T]) !&vtl.Tensor[T] {
	return gradient.nmap([cached], fn [T](vals []T, i []int) T {
		x := vtl.cast[f64](vals[1])
		sig := stable_sigmoid(x)
		derivative := sig * (1.0 + x * (1.0 - sig))
		return vals[0] * vtl.cast[T](derivative)
	})
}

// mish applies the Mish activation: x * tanh(softplus(x)).
// softplus(x) = log(1 + exp(x))

// mish exposes this operation as part of the public API.

// mish exposes this operation as part of the public API.
@[inline]
pub fn mish[T](x &vtl.Tensor[T]) &vtl.Tensor[T] {
	return x.map_values(fn [T](val T) T {
		value := vtl.cast[f64](val)
		softplus_value := if value > 0 {
			value + math.log1p(math.exp(-value))
		} else {
			math.log1p(math.exp(value))
		}
		return vtl.cast[T](value * math.tanh(softplus_value))
	})
}

// deriv_mish computes the derivative of Mish(x) = x * tanh(softplus(x)).
// d/dx Mish = tanh(softplus(x)) + x * (1 - tanh^2(softplus(x))) * sigmoid(x)

// deriv_mish exposes this operation as part of the public API.

// deriv_mish exposes this operation as part of the public API.
@[inline]
pub fn deriv_mish[T](gradient &vtl.Tensor[T], cached &vtl.Tensor[T]) !&vtl.Tensor[T] {
	return gradient.nmap([cached], fn [T](vals []T, i []int) T {
		x := vtl.cast[f64](vals[1])
		softplus_value := if x > 0 {
			x + math.log1p(math.exp(-x))
		} else {
			math.log1p(math.exp(x))
		}
		tanh_softplus := math.tanh(softplus_value)
		sigmoid := if x >= 0 {
			1.0 / (1.0 + math.exp(-x))
		} else {
			exp_x := math.exp(x)
			exp_x / (1.0 + exp_x)
		}
		derivative := tanh_softplus + x * (1.0 - tanh_softplus * tanh_softplus) * sigmoid
		return vals[0] * vtl.cast[T](derivative)
	})
}

// softplus computes log(1 + exp(x)) using a stable formulation.
@[inline]
pub fn softplus[T](x &vtl.Tensor[T]) &vtl.Tensor[T] {
	return x.map_values(fn [T](val T) T {
		v := vtl.cast[f64](val)
		return if v > 0 {
			vtl.cast[T](v + math.log1p(math.exp(-v)))
		} else {
			vtl.cast[T](math.log1p(math.exp(v)))
		}
	})
}

// deriv_softplus multiplies by sigmoid(x), the derivative of softplus.
@[direct_array_access]
pub fn deriv_softplus[T](gradient &vtl.Tensor[T], cached &vtl.Tensor[T]) !&vtl.Tensor[T] {
	if can_flat_activation_backward[T](gradient, cached) {
		mut result := vtl.tensor_like[T](gradient)
		for i in 0 .. gradient.size {
			x := vtl.cast[f64](cached.data.data[i])
			result.data.data[i] = gradient.data.data[i] * vtl.cast[T](stable_sigmoid(x))
		}
		return result
	}
	return gradient.nmap([cached], fn [T](vals []T, _ []int) T {
		x := vtl.cast[f64](vals[1])
		return vals[0] * vtl.cast[T](stable_sigmoid(x))
	})
}

const selu_alpha = 1.6732632423543772
const selu_scale = 1.0507009873554805

// selu applies the scaled exponential linear unit.
@[inline]
pub fn selu[T](x &vtl.Tensor[T]) &vtl.Tensor[T] {
	return x.map_values(fn [T](val T) T {
		if val > vtl.cast[T](0) {
			return vtl.cast[T](selu_scale) * val
		}
		return vtl.cast[T](selu_scale * selu_alpha) * vtl.cast[T](math.expm1(vtl.cast[f64](val)))
	})
}

// deriv_selu multiplies by the derivative of SELU at the cached input.
@[inline]
pub fn deriv_selu[T](gradient &vtl.Tensor[T], cached &vtl.Tensor[T]) !&vtl.Tensor[T] {
	return gradient.nmap([cached], fn [T](vals []T, _ []int) T {
		derivative := if vals[1] > vtl.cast[T](0) {
			selu_scale
		} else {
			selu_scale * selu_alpha * math.exp(vtl.cast[f64](vals[1]))
		}
		return vals[0] * vtl.cast[T](derivative)
	})
}

// hardswish applies x * clamp(x + 3, 0, 6) / 6.
@[inline]
pub fn hardswish[T](x &vtl.Tensor[T]) &vtl.Tensor[T] {
	return x.map_values(fn [T](val T) T {
		v := vtl.cast[f64](val)
		if v != v {
			return val
		}
		if v <= -3.0 {
			return vtl.cast[T](0)
		}
		if v >= 3.0 {
			return val
		}
		return vtl.cast[T](v * math.max(0.0, math.min(v + 3.0, 6.0)) / 6.0)
	})
}

// deriv_hardswish multiplies by the piecewise derivative of HardSwish.
@[inline]
pub fn deriv_hardswish[T](gradient &vtl.Tensor[T], cached &vtl.Tensor[T]) !&vtl.Tensor[T] {
	return gradient.nmap([cached], fn [T](vals []T, _ []int) T {
		x := vtl.cast[f64](vals[1])
		derivative := if x <= -3.0 {
			0.0
		} else if x >= 3.0 {
			1.0
		} else {
			(2.0 * x + 3.0) / 6.0
		}
		return vals[0] * vtl.cast[T](derivative)
	})
}

// deriv_softmax computes the Jacobian-vector product for softmax.
// For a softmax slice s_i = exp(x_i) / sum_j exp(x_j), the Jacobian is:
//   dL/dx_k = sum_i L_i * ds_i/dx_k
//   ds_i/dx_k = s_i * (delta_ik - s_k)   (i = k: s_i*(1-s_i), i ≠ k: -s_i*s_k)
//
// We implement the fast "jacobian * grad" version: grad_out * J^T gives
//   dL/dx_k = sum_i grad_out_i * ds_i/dx_k = grad_out_i * s_i * (delta_ik - s_k)
//           = s_k * (grad_out_k - sum_i grad_out_i * s_i)

// deriv_softmax exposes this operation as part of the public API.

// deriv_softmax exposes this operation as part of the public API.
@[inline]
pub fn deriv_softmax[T](gradient &vtl.Tensor[T], input &vtl.Tensor[T], dim int) !&vtl.Tensor[T] {
	shape := input.shape
	ndim := shape.len
	actual_dim := if dim < 0 { ndim + dim } else { dim }
	n := shape[actual_dim]

	if actual_dim != ndim - 1 {
		return error('deriv_softmax: only last-dimension softmax is implemented')
	}

	// Compute number of rows = product of all dims except last
	mut nrows := 1
	for d in 0 .. ndim - 1 {
		nrows *= shape[d]
	}
	mut output := vtl.zeros[T](shape)

	// Recompute softmax per row to get the jacobian contraction
	for r in 0 .. nrows {
		base := r * n
		// Recompute softmax on the input (not softmax output) for backward
		mut max_val := input.get_nth(base)
		for c in 1 .. n {
			v := input.get_nth(base + c)
			if v > max_val { max_val = v }
		}
		mut sum_exp := vtl.cast[T](0)
		mut softmax_vals := []T{len: n}
		for c in 0 .. n {
			exp_val := vtl.cast[T](math.exp(vtl.cast[f64](input.get_nth(base + c) - max_val)))
			softmax_vals[c] = exp_val
			sum_exp += exp_val
		}
		for c in 0 .. n {
			softmax_vals[c] = softmax_vals[c] / sum_exp
		}
		// weighted_sum = sum_i grad_i * softmax_i
		mut weighted_sum := vtl.cast[T](0)
		for c in 0 .. n {
			weighted_sum += gradient.get_nth(base + c) * softmax_vals[c]
		}
		// dL/dx_k = softmax_k * (grad_k - weighted_sum)
		for c in 0 .. n {
			grad_val := gradient.get_nth(base + c)
			output.set_nth(base + c, softmax_vals[c] * (grad_val - weighted_sum))
		}
	}
	return output
}

// sigmoid_cross_entropy computes the sigmoid cross entropy between
// the labels and the predictions.
// Uses the numerically stable logsumexp formulation (Arraymancer source of truth):
//   loss = mean( -y*x + max(x,0) + log1p(exp(-|x|)) )

// sigmoid_cross_entropy exposes this operation as part of the public API.

// sigmoid_cross_entropy exposes this operation as part of the public API.
@[inline]
pub fn sigmoid_cross_entropy[T](input &vtl.Tensor[T], target &vtl.Tensor[T]) !&vtl.Tensor[T] {
	batch_size := input.shape[0]
	// B3 fix: reshape target from [batch] to [batch, 1] to match input shape [batch, 1]
	target_2d := target.reshape([batch_size, 1])!
	// B4 fix: numerically stable logsumexp formula aligned with Arraymancer
	sum := input.nreduce([target_2d], vtl.cast[T](0), fn [T](acc T, vals []T, i []int) T {
		x := f64(vals[0])
		y := f64(vals[1])
		next := -y * x + math.max(x, f64(0)) + math.log1p(math.exp(-math.abs(x)))
		return acc + vtl.cast[T](next)
	})!
	result := sum / vtl.cast[T](batch_size)
	return vtl.from_1d([result])
}

// mse squared error between the labels and the predictions

// mse exposes this operation as part of the public API.

// mse exposes this operation as part of the public API.
@[inline]
pub fn mse[T](input &vtl.Tensor[T], target &vtl.Tensor[T]) !&vtl.Tensor[T] {
	sum := input.nreduce([target], vtl.cast[T](0), fn [T](acc T, vals []T, i []int) T {
		next := vtl.cast[T](math.pow(f64(vals[0] - vals[1]), 2.0))
		return acc + next
	})!
	size := input.size()
	result := sum / vtl.cast[T](size)
	return vtl.from_1d([result])
}

// softmax_cross_entropy computes the mean cross-entropy loss for a batch of
// logit vectors using the numerically stable log-sum-exp trick.
//
// input:  [batch_size, n_classes] — raw logits (unnormalised scores)
// target: [batch_size, n_classes] — one-hot or soft label targets
// returns: scalar loss tensor of shape [1]
//
// Formula (Arraymancer-style, numerically stable):
//   For each sample i:
//     lse_i = log( sum_j exp(logit_ij - max_i) ) + max_i
//     loss_i = lse_i - sum_j(target_ij * logit_ij)
//   mean_loss = mean over batch

// softmax_cross_entropy exposes this operation as part of the public API.

// softmax_cross_entropy exposes this operation as part of the public API.
@[inline]
pub fn softmax_cross_entropy[T](input &vtl.Tensor[T], target &vtl.Tensor[T]) !&vtl.Tensor[T] {
	batch_size := input.shape[0]
	n_classes := input.shape[1]
	mut total_loss := f64(0)
	for i in 0 .. batch_size {
		// Compute per-sample max for numerical stability
		mut max_logit := f64(input.get([i, 0]))
		for c in 1 .. n_classes {
			v := f64(input.get([i, c]))
			if v > max_logit {
				max_logit = v
			}
		}
		// log-sum-exp
		mut sum_exp := f64(0)
		for c in 0 .. n_classes {
			sum_exp += math.exp(f64(input.get([i, c])) - max_logit)
		}
		lse := math.log(sum_exp) + max_logit
		// dot(target_i, logit_i)
		mut dot := f64(0)
		for c in 0 .. n_classes {
			dot += f64(target.get([i, c])) * f64(input.get([i, c]))
		}
		total_loss += lse - dot
	}
	mean_loss := total_loss / f64(batch_size)
	return vtl.from_1d([vtl.cast[T](mean_loss)])
}

// softmax_forward computes softmax along a specified dimension.
pub fn softmax_forward[T](input &vtl.Tensor[T], dim int) !&vtl.Tensor[T] {
	shape := input.shape
	ndim := shape.len
	actual_dim := if dim < 0 { ndim + dim } else { dim }
	if actual_dim < 0 || actual_dim >= ndim {
		return error('softmax_forward: dimension ${dim} out of range for rank ${ndim}')
	}
	n := shape[actual_dim]

	if actual_dim != ndim - 1 {
		return error('softmax_forward: only last-dimension softmax is implemented')
	}

	size := input.size()
	mut output := vtl.empty[T](shape, memory: .row_major)
	if size == 0 || n == 0 {
		return output
	}
	rows := size / n
	if input.is_row_major_contiguous() && input.data.data.len == input.size {
		softmax_forward_contiguous[T](input.data.data, rows, n, mut output.data.data)
		return output
	}

	softmax_forward_strided[T](input, rows, n, mut output.data.data)
	return output
}

@[direct_array_access]
fn softmax_forward_contiguous[T](in_data []T, rows int, n int, mut out_data []T) {
	$if T is f32 {
		in_f32 := unsafe { []f32(in_data) }
		mut out_f32 := unsafe { []f32(out_data) }
		for r in 0 .. rows {
			base := r * n
			if n <= 16 {
				mut max_val := in_f32[base]
				for c in 1 .. n {
					v := in_f32[base + c]
					if v > max_val {
						max_val = v
					}
				}
				mut exp_sum := f32(0)
				for c in 0 .. n {
					e := f32(math.exp(f64(in_f32[base + c] - max_val)))
					out_f32[base + c] = e
					exp_sum += e
				}
				inv_sum := f32(1.0) / exp_sum
				for c in 0 .. n {
					out_f32[base + c] *= inv_sum
				}
			} else {
				mut max_val := in_f32[base]
				if n >= 256 {
					max_val = vsl_f32.max_unitary(in_f32[base..base + n])
				} else {
					for c in 1 .. n {
						v := in_f32[base + c]
						if v > max_val {
							max_val = v
						}
					}
				}
				for c in 0 .. n {
					out_f32[base + c] = in_f32[base + c] - max_val
				}
				vsl_f32.exp_unitary_to(mut out_f32[base..base + n], out_f32[base..base + n])
				mut exp_sum := f32(0)
				if n >= 256 {
					exp_sum = vsl_f32.sum_unitary(out_f32[base..base + n])
				} else {
					for c in 0 .. n {
						exp_sum += out_f32[base + c]
					}
				}
				inv_sum := f32(1.0) / exp_sum
				for c in 0 .. n {
					out_f32[base + c] *= inv_sum
				}
			}
		}
	} $else $if T is f64 {
		in_f64 := unsafe { []f64(in_data) }
		mut out_f64 := unsafe { []f64(out_data) }
		for r in 0 .. rows {
			base := r * n
			if n <= 16 {
				mut max_val := in_f64[base]
				for c in 1 .. n {
					v := in_f64[base + c]
					if v > max_val {
						max_val = v
					}
				}
				mut exp_sum := 0.0
				for c in 0 .. n {
					e := math.exp(in_f64[base + c] - max_val)
					out_f64[base + c] = e
					exp_sum += e
				}
				inv_sum := 1.0 / exp_sum
				for c in 0 .. n {
					out_f64[base + c] *= inv_sum
				}
			} else {
				mut max_val := in_f64[base]
				if n >= 256 {
					max_val = vsl_f64.max_unitary(in_f64[base..base + n])
				} else {
					for c in 1 .. n {
						v := in_f64[base + c]
						if v > max_val {
							max_val = v
						}
					}
				}
				for c in 0 .. n {
					out_f64[base + c] = in_f64[base + c] - max_val
				}
				vsl_f64.exp_unitary_to(mut out_f64[base..base + n], out_f64[base..base + n])
				mut exp_sum := 0.0
				if n >= 256 {
					exp_sum = vsl_f64.sum_unitary(out_f64[base..base + n])
				} else {
					for c in 0 .. n {
						exp_sum += out_f64[base + c]
					}
				}
				inv_sum := 1.0 / exp_sum
				for c in 0 .. n {
					out_f64[base + c] *= inv_sum
				}
			}
		}
	} $else {
		for r in 0 .. rows {
			base := r * n
			mut max_val := f64(in_data[base])
			for c in 1 .. n {
				v := f64(in_data[base + c])
				if v > max_val {
					max_val = v
				}
			}
			mut exp_sum := 0.0
			for c in 0 .. n {
				e := math.exp(f64(in_data[base + c]) - max_val)
				out_data[base + c] = vtl.cast[T](e)
				exp_sum += e
			}
			inv_sum := 1.0 / exp_sum
			for c in 0 .. n {
				out_data[base + c] = vtl.cast[T](f64(out_data[base + c]) * inv_sum)
			}
		}
	}
}

fn softmax_forward_strided[T](input &vtl.Tensor[T], rows int, n int, mut out_data []T) {
	mut row_exp := []f64{len: n}
	for r in 0 .. rows {
		base := r * n
		mut max_val := f64(input.get_nth(base))
		for c in 1 .. n {
			v := f64(input.get_nth(base + c))
			if v > max_val {
				max_val = v
			}
		}
		mut exp_sum := 0.0
		for c in 0 .. n {
			e := math.exp(f64(input.get_nth(base + c)) - max_val)
			row_exp[c] = e
			exp_sum += e
		}
		inv_sum := 1.0 / exp_sum
		for c in 0 .. n {
			out_data[base + c] = vtl.cast[T](row_exp[c] * inv_sum)
		}
	}
}
