module internal

import math
import vsl.float.float32 as vsl_f32
import vsl.float.float64 as vsl_f64
import vtl

// rms_norm_forward normalizes each trailing normalized_shape block by its root
// mean square and optionally applies a per-element weight.
pub fn rms_norm_forward[T](input &vtl.Tensor[T], weight &vtl.Tensor[T], normalized_shape []int, eps f64) !&vtl.Tensor[T] {
	normalized_size := rms_norm_validate(input, weight, normalized_shape, eps)!
	has_weight := weight != unsafe { nil }
	if input.is_row_major_contiguous() && input.data.data.len == input.size
		&& (!has_weight || (weight.is_row_major_contiguous() && weight.data.data.len == weight.size)) {
		mut output := vtl.empty[T](input.shape, memory: .row_major)
		if input.size == 0 {
			return output
		}
		weight_data := if has_weight { weight.data.data } else { []T{} }
		rms_norm_forward_contiguous[T](input.data.data, weight_data, has_weight, normalized_size,
			eps, mut output.data.data)
		return output
	}
	input_data := input.to_array()
	weight_data := if has_weight { weight.to_array() } else { []T{} }
	mut output := vtl.empty[T](input.shape, memory: .row_major)
	if input_data.len > 0 {
		rms_norm_forward_contiguous[T](input_data, weight_data, has_weight, normalized_size, eps, mut
			output.data.data)
	}
	return output
}

@[direct_array_access]
fn rms_norm_forward_contiguous[T](input_data []T, weight_data []T, has_weight bool, normalized_size int, eps f64, mut out_data []T) {
	blocks := input_data.len / normalized_size
	$if T is f32 {
		in_f32 := unsafe { []f32(input_data) }
		w_f32 := unsafe { []f32(weight_data) }
		mut out_f32 := unsafe { []f32(out_data) }
		for block in 0 .. blocks {
			base := block * normalized_size
			mut square_sum := f64(0)
			if normalized_size >= 512 {
				square_sum = f64(vsl_f32.dot_unitary(in_f32[base..base + normalized_size],
					in_f32[base..base + normalized_size]))
			} else {
				for i in 0 .. normalized_size {
					v := f64(in_f32[base + i])
					square_sum += v * v
				}
			}
			inv_rms := f32(1.0 / math.sqrt(square_sum / f64(normalized_size) + eps))
			if has_weight {
				for i in 0 .. normalized_size {
					out_f32[base + i] = in_f32[base + i] * inv_rms * w_f32[i]
				}
			} else {
				for i in 0 .. normalized_size {
					out_f32[base + i] = in_f32[base + i] * inv_rms
				}
			}
		}
	} $else $if T is f64 {
		in_f64 := unsafe { []f64(input_data) }
		w_f64 := unsafe { []f64(weight_data) }
		mut out_f64 := unsafe { []f64(out_data) }
		for block in 0 .. blocks {
			base := block * normalized_size
			mut square_sum := 0.0
			if normalized_size >= 512 {
				square_sum = vsl_f64.dot_unitary(in_f64[base..base + normalized_size],
					in_f64[base..base + normalized_size])
			} else {
				for i in 0 .. normalized_size {
					v := in_f64[base + i]
					square_sum += v * v
				}
			}
			inv_rms := 1.0 / math.sqrt(square_sum / f64(normalized_size) + eps)
			if has_weight {
				for i in 0 .. normalized_size {
					out_f64[base + i] = in_f64[base + i] * inv_rms * w_f64[i]
				}
			} else {
				for i in 0 .. normalized_size {
					out_f64[base + i] = in_f64[base + i] * inv_rms
				}
			}
		}
	} $else {
		for block in 0 .. blocks {
			mut square_sum := 0.0
			base := block * normalized_size
			for i in 0 .. normalized_size {
				value := f64(input_data[base + i])
				square_sum += value * value
			}
			inv_rms := 1.0 / math.sqrt(square_sum / f64(normalized_size) + eps)
			for i in 0 .. normalized_size {
				weight_value := if has_weight { f64(weight_data[i]) } else { 1.0 }
				out_data[base + i] = vtl.cast[T](f64(input_data[base + i]) * inv_rms * weight_value)
			}
		}
	}
}

// rms_norm_backward computes input and optional per-element weight gradients.
@[direct_array_access]
pub fn rms_norm_backward[T](gradient &vtl.Tensor[T], input &vtl.Tensor[T], weight &vtl.Tensor[T], normalized_shape []int, eps f64) ![]&vtl.Tensor[T] {
	normalized_size := rms_norm_validate(input, weight, normalized_shape, eps)!
	if gradient.shape != input.shape {
		return error('rms_norm_backward: gradient shape must match input shape')
	}
	has_weight := weight != unsafe { nil }
	input_data := if input.is_row_major_contiguous() && input.data.data.len == input.size {
		input.data.data
	} else {
		input.to_array()
	}
	gradient_data := if gradient.is_row_major_contiguous() && gradient.data.data.len == gradient.size {
		gradient.data.data
	} else {
		gradient.to_array()
	}
	weight_data := if !has_weight {
		[]T{}
	} else if weight.is_row_major_contiguous() && weight.data.data.len == weight.size {
		weight.data.data
	} else {
		weight.to_array()
	}
	mut dx_tensor := vtl.empty[T](input.shape, memory: .row_major)
	mut dweight := []f64{len: normalized_size}
	for block in 0 .. input_data.len / normalized_size {
		base := block * normalized_size
		mut square_sum := 0.0
		for i in 0 .. normalized_size {
			value := f64(input_data[base + i])
			square_sum += value * value
		}
		inv_rms := 1.0 / math.sqrt(square_sum / f64(normalized_size) + eps)
		mut weighted_dot := 0.0
		for i in 0 .. normalized_size {
			value := f64(input_data[base + i])
			upstream := f64(gradient_data[base + i])
			weight_value := if has_weight { f64(weight_data[i]) } else { 1.0 }
			weighted_dot += upstream * weight_value * value
			dweight[i] += upstream * value * inv_rms
		}
		correction := inv_rms * inv_rms * inv_rms * weighted_dot / f64(normalized_size)
		for i in 0 .. normalized_size {
			upstream := f64(gradient_data[base + i])
			weight_value := if has_weight { f64(weight_data[i]) } else { 1.0 }
			dx_tensor.data.data[base + i] = vtl.cast[T](inv_rms * upstream * weight_value - f64(input_data[base + i]) * correction)
		}
	}
	mut gradients := [dx_tensor]
	if has_weight {
		mut dw_tensor := vtl.empty[T](normalized_shape, memory: .row_major)
		for i in 0 .. normalized_size {
			dw_tensor.data.data[i] = vtl.cast[T](dweight[i])
		}
		gradients << dw_tensor
	}
	return gradients
}

fn rms_norm_validate[T](input &vtl.Tensor[T], weight &vtl.Tensor[T], normalized_shape []int, eps f64) !int {
	if normalized_shape.len == 0 || normalized_shape.len > input.shape.len {
		return error('rms_norm: normalized_shape must contain between one and input rank dimensions')
	}
	if !math.is_finite(eps) || eps < 0 {
		return error('rms_norm: eps must be finite and non-negative')
	}
	mut normalized_size := 1
	for i, dim in normalized_shape {
		if dim <= 0 || input.shape[input.shape.len - normalized_shape.len + i] != dim {
			return error('rms_norm: normalized_shape must match the trailing input dimensions')
		}
		if normalized_size > max_int / dim {
			return error('rms_norm: normalized_shape size overflows int')
		}
		normalized_size *= dim
	}
	if weight != unsafe { nil } && weight.shape != normalized_shape {
		return error('rms_norm: weight shape must match normalized_shape')
	}
	if input.size % normalized_size != 0 {
		return error('rms_norm: input size must be divisible by normalized_shape size')
	}
	return normalized_size
}
