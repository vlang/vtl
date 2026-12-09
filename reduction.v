module vtl

import math

// argmax_axis returns the indices of the maximum values along the given axis.

// argmax_axis exposes this operation as part of the public API.

// argmax_axis exposes this operation as part of the public API.
@[inline]
pub fn (t &Tensor[T]) argmax_axis[T](axis int) !&Tensor[int] {
	shape := t.shape
	rank := shape.len
	if rank == 0 {
		return error('argmax_axis: tensor has no dimensions')
	}
	mut na := axis
	if axis < 0 {
		na = axis + rank
	}
	if na < 0 || na >= rank {
		return error('argmax_axis: axis ${axis} out of bounds for shape ${shape}')
	}

	if shape[na] == 0 {
		return error('argmax_axis: cannot reduce an empty axis')
	}

	mut out_shape := shape.clone()
	out_shape[na] = 1
	mut result := empty[int](out_shape)
	if result.size == 0 {
		return result
	}

	// Dense row-major fast path: linear indexing with no per-row
	// allocation and no multi-index decode. A leading NaN wins; otherwise
	// the first NaN wins, matching NumPy. Ties keep the earlier index.
	if t.is_row_major_contiguous() && t.data.data.len >= t.size {
		arg_extrema_axis_contiguous[T](t, na, mut result, true)
		return result
	}

	mut out_strides := []int{len: rank}
	out_strides[rank - 1] = 1
	for i := rank - 2; i >= 0; i-- {
		out_strides[i] = out_strides[i + 1] * out_shape[i + 1]
	}

	mut outer_idx := []int{len: rank}
	for {
		mut input_idx := outer_idx.clone()
		mut best_val := t.get(input_idx)
		mut best_is_nan := math.is_nan(f64(best_val))
		mut best_arg := 0
		for j := 1; j < shape[na]; j++ {
			input_idx[na] = j
			val := t.get(input_idx)
			if best_is_nan {
				break
			}
			if math.is_nan(f64(val)) {
				best_arg = j
				break
			}
			if val > best_val {
				best_val = val
				best_arg = j
			}
		}
		mut out_lin := 0
		for i := 0; i < rank; i++ {
			out_lin += outer_idx[i] * out_strides[i]
		}
		result.set_nth(out_lin, best_arg)

		mut done := true
		for i := rank - 1; i >= 0; i-- {
			if i == na {
				continue
			}
			outer_idx[i]++
			if outer_idx[i] < shape[i] {
				done = false
				break
			}
			outer_idx[i] = 0
		}
		if done {
			break
		}
	}
	return result
}

// argmin_axis returns the indices of the minimum values along the given axis.

// argmin_axis exposes this operation as part of the public API.

// argmin_axis exposes this operation as part of the public API.
@[inline]
pub fn (t &Tensor[T]) argmin_axis[T](axis int) !&Tensor[int] {
	shape := t.shape
	rank := shape.len
	if rank == 0 {
		return error('argmin_axis: tensor has no dimensions')
	}
	mut na := axis
	if axis < 0 {
		na = axis + rank
	}
	if na < 0 || na >= rank {
		return error('argmin_axis: axis ${axis} out of bounds for shape ${shape}')
	}

	if shape[na] == 0 {
		return error('argmin_axis: cannot reduce an empty axis')
	}

	mut out_shape := shape.clone()
	out_shape[na] = 1
	mut result := empty[int](out_shape)
	if result.size == 0 {
		return result
	}

	// Dense row-major fast path: linear indexing with no per-row
	// allocation and no multi-index decode. A leading NaN wins; otherwise
	// the first NaN wins, matching NumPy. Ties keep the earlier index.
	if t.is_row_major_contiguous() && t.data.data.len >= t.size {
		arg_extrema_axis_contiguous[T](t, na, mut result, false)
		return result
	}

	mut out_strides := []int{len: rank}
	out_strides[rank - 1] = 1
	for i := rank - 2; i >= 0; i-- {
		out_strides[i] = out_strides[i + 1] * out_shape[i + 1]
	}

	mut outer_idx := []int{len: rank}
	for {
		mut input_idx := outer_idx.clone()
		mut best_val := t.get(input_idx)
		mut best_is_nan := math.is_nan(f64(best_val))
		mut best_arg := 0
		for j := 1; j < shape[na]; j++ {
			input_idx[na] = j
			val := t.get(input_idx)
			if best_is_nan {
				break
			}
			if math.is_nan(f64(val)) {
				best_arg = j
				break
			}
			if val < best_val {
				best_val = val
				best_arg = j
			}
		}
		mut out_lin := 0
		for i := 0; i < rank; i++ {
			out_lin += outer_idx[i] * out_strides[i]
		}
		result.set_nth(out_lin, best_arg)

		mut done := true
		for i := rank - 1; i >= 0; i-- {
			if i == na {
				continue
			}
			outer_idx[i]++
			if outer_idx[i] < shape[i] {
				done = false
				break
			}
			outer_idx[i] = 0
		}
		if done {
			break
		}
	}
	return result
}

// arg_extrema_axis_contiguous is the dense row-major fast path behind
// argmax_axis (maximum=true) and argmin_axis (maximum=false). The caller
// guarantees validated shapes and dense storage, so indexing is linear
// with no per-row allocation and no multi-index decode. A leading NaN wins;
// otherwise the first NaN wins, matching NumPy. Ties keep the earlier index.
@[direct_array_access]
fn arg_extrema_axis_contiguous[T](t &Tensor[T], na int, mut result &Tensor[int], maximum bool) {
	shape := t.shape
	rank := shape.len
	axis_size := shape[na]
	// Dense row-major strides, computed once (mirrors extrema_axis).
	mut in_strides := []int{len: rank}
	in_strides[rank - 1] = 1
	for i := rank - 2; i >= 0; i-- {
		in_strides[i] = in_strides[i + 1] * shape[i + 1]
	}
	axis_stride := in_strides[na]
	// Output strides: the reduced axis has extent 1.
	mut out_strides := []int{len: rank}
	out_strides[rank - 1] = 1
	for i := rank - 2; i >= 0; i-- {
		d := if i + 1 == na { 1 } else { shape[i + 1] }
		out_strides[i] = out_strides[i + 1] * d
	}
	mut outer := []int{len: rank}
	for {
		mut base := 0
		for i in 0 .. rank {
			base += outer[i] * in_strides[i]
		}
		if axis_stride == 1 {
			// Innermost axis: each line is a dense slice, use the vsl kernel.
			fast_at, fast_ok := fast_arg_extreme[T](t.data.data[base..base + axis_size], maximum)
			if fast_ok {
				mut fast_out := 0
				for i in 0 .. rank {
					fast_out += outer[i] * out_strides[i]
				}
				result.set_nth(fast_out, fast_at)
				mut fast_done := true
				for i := rank - 1; i >= 0; i-- {
					if i == na {
						continue
					}
					outer[i]++
					if outer[i] < shape[i] {
						fast_done = false
						break
					}
					outer[i] = 0
				}
				if fast_done {
					break
				}
				continue
			}
		}
		mut best_arg := 0
		mut best_val := t.data.data[base]
		mut best_is_nan := math.is_nan(f64(best_val))
		for j := 1; j < axis_size; j++ {
			val := t.data.data[base + j * axis_stride]
			if best_is_nan {
				break
			}
			if math.is_nan(f64(val)) {
				best_arg = j
				break
			}
			if maximum && val > best_val {
				best_val = val
				best_arg = j
			}
			if !maximum && val < best_val {
				best_val = val
				best_arg = j
			}
		}
		mut out_lin := 0
		for i in 0 .. rank {
			out_lin += outer[i] * out_strides[i]
		}
		result.set_nth(out_lin, best_arg)
		// Odometer over outer dims; one index array reused, never cloned.
		mut done := true
		for i := rank - 1; i >= 0; i-- {
			if i == na {
				continue
			}
			outer[i]++
			if outer[i] < shape[i] {
				done = false
				break
			}
			outer[i] = 0
		}
		if done {
			break
		}
	}
}

// max_axis returns the maximum value along the given axis as a reduced tensor.

// max_axis exposes this operation as part of the public API.

// max_axis exposes this operation as part of the public API.
@[inline]
pub fn (t &Tensor[T]) max_axis[T](axis int) !&Tensor[T] {
	return extrema_axis[T](t, axis, true)
}

// min_axis returns the minimum value along the given axis as a reduced tensor.

// min_axis exposes this operation as part of the public API.

// min_axis exposes this operation as part of the public API.
@[inline]
pub fn (t &Tensor[T]) min_axis[T](axis int) !&Tensor[T] {
	return extrema_axis[T](t, axis, false)
}

// max_axis_with_keepdims returns maximum values with the reduced axis
// optionally retained with length one.
pub fn (t &Tensor[T]) max_axis_with_keepdims[T](axis int, keepdims bool) !&Tensor[T] {
	if keepdims {
		return t.max_axis[T](axis)
	}
	return t.max_axis_squeeze[T](axis)
}

// min_axis_with_keepdims returns minimum values with the reduced axis
// optionally retained with length one.
pub fn (t &Tensor[T]) min_axis_with_keepdims[T](axis int, keepdims bool) !&Tensor[T] {
	if keepdims {
		return t.min_axis[T](axis)
	}
	return t.min_axis_squeeze[T](axis)
}

fn extrema_axis[T](t &Tensor[T], axis int, maximum bool) !&Tensor[T] {
	shape := t.shape
	rank := shape.len
	if rank == 0 {
		return error('extrema_axis: tensor has no dimensions')
	}
	axis_index := if axis < 0 { axis + rank } else { axis }
	if axis_index < 0 || axis_index >= rank {
		return error('axis ${axis} out of bounds for shape ${shape}')
	}
	if shape[axis_index] == 0 {
		return error('cannot reduce an empty axis')
	}

	mut output_shape := shape.clone()
	output_shape[axis_index] = 1
	mut result := empty[T](output_shape)
	if result.size == 0 {
		return result
	}
	// Dense row-major fast path: linear indexing with no multi-index
	// decode (mirrors the contiguous branch convention of cumsum/cumprod
	// and arg_extrema_axis_contiguous). NaN semantics match exactly:
	// any NaN poisons the line, otherwise the extremum wins ties by
	// first occurrence.
	if t.is_row_major_contiguous() && t.data.data.len >= t.size {
		extrema_axis_contiguous[T](t, axis_index, maximum, mut result)
		return result
	}
	mut output_strides := []int{len: rank}
	output_strides[rank - 1] = 1
	for dimension := rank - 2; dimension >= 0; dimension-- {
		output_strides[dimension] = output_strides[dimension + 1] * output_shape[dimension + 1]
	}
	mut axis_stride := 1
	for dimension in axis_index + 1 .. rank {
		axis_stride *= shape[dimension]
	}
	mut outer_index := []int{len: rank}
	for {
		mut base_index := 0
		for dimension, coordinate in outer_index {
			base_index = base_index * shape[dimension] + coordinate
		}
		mut best_value := t.get_nth(base_index)
		mut best_is_nan := value_is_nan[T](best_value)
		for position in 1 .. shape[axis_index] {
			value := t.get_nth(base_index + position * axis_stride)
			value_nan := value_is_nan[T](value)
			if value_nan {
				best_value = value
				best_is_nan = true
			} else if !best_is_nan && (if maximum { value > best_value } else { value < best_value }) {
				best_value = value
			}
		}
		mut output_index := 0
		for dimension, coordinate in outer_index {
			output_index += coordinate * output_strides[dimension]
		}
		result.set_nth(output_index, best_value)

		mut done := true
		for dimension := rank - 1; dimension >= 0; dimension-- {
			if dimension == axis_index {
				continue
			}
			outer_index[dimension]++
			if outer_index[dimension] < shape[dimension] {
				done = false
				break
			}
			outer_index[dimension] = 0
		}
		if done {
			break
		}
	}
	return result
}

// extrema_axis_contiguous is the dense row-major fast path behind
// max_axis/min_axis (via extrema_axis). The caller guarantees validated
// shapes and dense storage, so indexing is linear with no multi-index
// decode. NaN semantics match the generic path exactly.
@[direct_array_access]
fn extrema_axis_contiguous[T](t &Tensor[T], axis_index int, maximum bool, mut result &Tensor[T]) {
	shape := t.shape
	rank := shape.len
	axis_size := shape[axis_index]
	mut in_strides := []int{len: rank}
	in_strides[rank - 1] = 1
	for i := rank - 2; i >= 0; i-- {
		in_strides[i] = in_strides[i + 1] * shape[i + 1]
	}
	axis_stride := in_strides[axis_index]
	mut out_strides := []int{len: rank}
	out_strides[rank - 1] = 1
	for i := rank - 2; i >= 0; i-- {
		d := if i + 1 == axis_index { 1 } else { shape[i + 1] }
		out_strides[i] = out_strides[i + 1] * d
	}
	mut outer := []int{len: rank}
	for {
		mut base := 0
		for i in 0 .. rank {
			base += outer[i] * in_strides[i]
		}
		if axis_stride == 1 {
			// Innermost axis: dense line, value read back at the arg index.
			fast_at, fast_ok := fast_arg_extreme[T](t.data.data[base..base + axis_size], maximum)
			if fast_ok {
				mut fast_out := 0
				for i in 0 .. rank {
					fast_out += outer[i] * out_strides[i]
				}
				result.set_nth(fast_out, t.data.data[base + fast_at])
				mut fast_done := true
				for i := rank - 1; i >= 0; i-- {
					if i == axis_index {
						continue
					}
					outer[i]++
					if outer[i] < shape[i] {
						fast_done = false
						break
					}
					outer[i] = 0
				}
				if fast_done {
					break
				}
				continue
			}
		}
		mut best_value := t.data.data[base]
		mut best_is_nan := value_is_nan[T](best_value)
		for position in 1 .. axis_size {
			value := t.data.data[base + position * axis_stride]
			value_nan := value_is_nan[T](value)
			if value_nan {
				best_value = value
				best_is_nan = true
			} else if !best_is_nan && (if maximum { value > best_value } else { value < best_value }) {
				best_value = value
			}
		}
		mut out_lin := 0
		for i in 0 .. rank {
			out_lin += outer[i] * out_strides[i]
		}
		result.set_nth(out_lin, best_value)
		mut done := true
		for i := rank - 1; i >= 0; i-- {
			if i == axis_index {
				continue
			}
			outer[i]++
			if outer[i] < shape[i] {
				done = false
				break
			}
			outer[i] = 0
		}
		if done {
			break
		}
	}
}

fn value_is_nan[T](value T) bool {
	$if T is $float {
		return math.is_nan(f64(value))
	} $else {
		return false
	}
}

// max_axis_squeeze returns maximum values with the reduced axis removed,
// matching NumPy's default keepdims=false shape behavior.
pub fn (t &Tensor[T]) max_axis_squeeze[T](axis int) !&Tensor[T] {
	result := t.max_axis[T](axis)!
	na := if axis < 0 { axis + t.rank() } else { axis }
	return squeeze_reduction_axis[T](result, na)
}

// min_axis_squeeze returns minimum values with the reduced axis removed,
// matching NumPy's default keepdims=false shape behavior.
pub fn (t &Tensor[T]) min_axis_squeeze[T](axis int) !&Tensor[T] {
	result := t.min_axis[T](axis)!
	na := if axis < 0 { axis + t.rank() } else { axis }
	return squeeze_reduction_axis[T](result, na)
}

// max_axes reduces several axes by maximum. Negative axes are supported;
// duplicate axes return an error. An empty axes list returns a copy.
pub fn (t &Tensor[T]) max_axes[T](axes []int, keepdims bool) !&Tensor[T] {
	return extrema_axes[T](t, axes, keepdims, true)
}

// min_axes reduces several axes by minimum. Negative axes are supported;
// duplicate axes return an error. An empty axes list returns a copy.
pub fn (t &Tensor[T]) min_axes[T](axes []int, keepdims bool) !&Tensor[T] {
	return extrema_axes[T](t, axes, keepdims, false)
}

fn extrema_axes[T](t &Tensor[T], axes []int, keepdims bool, maximum bool) !&Tensor[T] {
	if axes.len == 0 {
		return t.copy(.row_major)
	}
	mut normalized := []int{cap: axes.len}
	for axis in axes {
		axis_index := if axis < 0 { axis + t.rank() } else { axis }
		if axis_index < 0 || axis_index >= t.rank() {
			return error('axis ${axis} out of bounds for rank ${t.rank()}')
		}
		if axis_index in normalized {
			return error('duplicate axis ${axis}')
		}
		normalized << axis_index
	}
	for i in 0 .. normalized.len {
		for j in i + 1 .. normalized.len {
			if normalized[i] < normalized[j] {
				normalized[i], normalized[j] = normalized[j], normalized[i]
			}
		}
	}
	mut output_shape := t.shape.clone()
	for axis_index in normalized {
		if output_shape[axis_index] == 0 {
			return error('cannot reduce an empty axis')
		}
		if keepdims {
			output_shape[axis_index] = 1
		}
	}
	if !keepdims {
		for axis_index in normalized {
			output_shape.delete(axis_index)
		}
	}
	if 0 in output_shape {
		return empty[T](output_shape)
	}
	mut result := t.copy(.row_major)
	for axis_index in normalized {
		if maximum {
			if keepdims {
				result = result.max_axis[T](axis_index)!
			} else {
				result = result.max_axis_squeeze[T](axis_index)!
			}
		} else if keepdims {
			result = result.min_axis[T](axis_index)!
		} else {
			result = result.min_axis_squeeze[T](axis_index)!
		}
	}
	return result
}

fn squeeze_reduction_axis[T](t &Tensor[T], axis int) !&Tensor[T] {
	mut shape := t.shape.clone()
	shape.delete(axis)
	if shape.len == 0 {
		shape = [1]
	}
	return t.reshape[T](shape)
}

// argmax_axis_with_keepdims returns maximum indices with optional axis
// retention.
pub fn (t &Tensor[T]) argmax_axis_with_keepdims[T](axis int, keepdims bool) !&Tensor[int] {
	result := t.argmax_axis[T](axis)!
	if keepdims {
		return result
	}
	na := if axis < 0 { axis + t.rank() } else { axis }
	return squeeze_reduction_axis[int](result, na)
}

// argmin_axis_with_keepdims returns minimum indices with optional axis
// retention.
pub fn (t &Tensor[T]) argmin_axis_with_keepdims[T](axis int, keepdims bool) !&Tensor[int] {
	result := t.argmin_axis[T](axis)!
	if keepdims {
		return result
	}
	na := if axis < 0 { axis + t.rank() } else { axis }
	return squeeze_reduction_axis[int](result, na)
}

// argmax_axis_squeeze returns the maximum indices with the reduced axis
// removed, matching NumPy's default keepdims=false behavior.
pub fn (t &Tensor[T]) argmax_axis_squeeze[T](axis int) !&Tensor[int] {
	return t.argmax_axis_with_keepdims[T](axis, false)
}

// argmin_axis_squeeze returns the minimum indices with the reduced axis
// removed, matching NumPy's default keepdims=false behavior.
pub fn (t &Tensor[T]) argmin_axis_squeeze[T](axis int) !&Tensor[int] {
	return t.argmin_axis_with_keepdims[T](axis, false)
}

// argmax returns the indices of the maximum values along the given axis.

// argmax exposes this operation as part of the public API.

// argmax exposes this operation as part of the public API.
@[inline]
pub fn (t &Tensor[T]) argmax[T](axis int) !&Tensor[int] {
	return t.argmax_axis(axis)
}

// argmin returns the indices of the minimum values along the given axis.

// argmin exposes this operation as part of the public API.

// argmin exposes this operation as part of the public API.
@[inline]
pub fn (t &Tensor[T]) argmin[T](axis int) !&Tensor[int] {
	return t.argmin_axis(axis)
}

// argmax_flat returns the flattened index of the first largest value. A NaN
// value is returned immediately, matching NumPy's argmax behavior.
pub fn (t &Tensor[T]) argmax_flat[T]() !int {
	if t.size == 0 {
		return error('argmax_flat: cannot reduce an empty tensor')
	}
	if t.is_row_major_contiguous() && t.data.data.len == t.size {
		fast_at, fast_ok := fast_arg_extreme[T](t.data.data, true)
		if fast_ok {
			return fast_at
		}
	}
	mut best_index := 0
	mut best_value := t.get_nth(0)
	if math.is_nan(f64(best_value)) {
		return best_index
	}
	for index in 1 .. t.size {
		value := t.get_nth(index)
		if math.is_nan(f64(value)) {
			return index
		}
		if value > best_value {
			best_value = value
			best_index = index
		}
	}
	return best_index
}

// argmin_flat returns the flattened index of the first smallest value. A NaN
// value is returned immediately, matching NumPy's argmin behavior.
pub fn (t &Tensor[T]) argmin_flat[T]() !int {
	if t.size == 0 {
		return error('argmin_flat: cannot reduce an empty tensor')
	}
	if t.is_row_major_contiguous() && t.data.data.len == t.size {
		fast_at, fast_ok := fast_arg_extreme[T](t.data.data, false)
		if fast_ok {
			return fast_at
		}
	}
	mut best_index := 0
	mut best_value := t.get_nth(0)
	if math.is_nan(f64(best_value)) {
		return best_index
	}
	for index in 1 .. t.size {
		value := t.get_nth(index)
		if math.is_nan(f64(value)) {
			return index
		}
		if value < best_value {
			best_value = value
			best_index = index
		}
	}
	return best_index
}

// nanargmax returns the flattened index of the largest non-NaN value. The
// first index wins ties, matching NumPy. Empty and all-NaN tensors return an error.
pub fn (t &Tensor[T]) nanargmax[T]() !int {
	if t.size == 0 {
		return error('nanargmax: tensor contains no non-NaN values')
	}
	mut found := false
	mut best_value := t.get_nth(0)
	mut best_index := 0
	for index in 0 .. t.size {
		value := t.get_nth(index)
		if math.is_nan(f64(value)) {
			continue
		}
		if !found || value > best_value {
			found = true
			best_value = value
			best_index = index
		}
	}
	if !found {
		return error('nanargmax: tensor contains no non-NaN values')
	}
	return best_index
}

// nanargmin returns the flattened index of the smallest non-NaN value. The
// first index wins ties, matching NumPy. Empty and all-NaN tensors return an error.
pub fn (t &Tensor[T]) nanargmin[T]() !int {
	if t.size == 0 {
		return error('nanargmin: tensor contains no non-NaN values')
	}
	mut found := false
	mut best_value := t.get_nth(0)
	mut best_index := 0
	for index in 0 .. t.size {
		value := t.get_nth(index)
		if math.is_nan(f64(value)) {
			continue
		}
		if !found || value < best_value {
			found = true
			best_value = value
			best_index = index
		}
	}
	if !found {
		return error('nanargmin: tensor contains no non-NaN values')
	}
	return best_index
}

// argmax_flat_with_keepdims returns the flattened maximum index as a tensor.
// When keepdims is true, the tensor retains the input rank with all dimensions
// set to one; otherwise it is scalar-shaped.
pub fn (t &Tensor[T]) argmax_flat_with_keepdims[T](keepdims bool) !&Tensor[int] {
	index := t.argmax_flat()!
	return flat_arg_index_tensor(index, t.rank(), keepdims)
}

// argmin_flat_with_keepdims returns the flattened minimum index as a tensor.
// When keepdims is true, the tensor retains the input rank with all dimensions
// set to one; otherwise it is scalar-shaped.
pub fn (t &Tensor[T]) argmin_flat_with_keepdims[T](keepdims bool) !&Tensor[int] {
	index := t.argmin_flat()!
	return flat_arg_index_tensor(index, t.rank(), keepdims)
}

// nanargmax_flat_with_keepdims returns the flattened non-NaN maximum index as
// a tensor, optionally retaining the input rank with length-one dimensions.
pub fn (t &Tensor[T]) nanargmax_flat_with_keepdims[T](keepdims bool) !&Tensor[int] {
	index := t.nanargmax()!
	return flat_arg_index_tensor(index, t.rank(), keepdims)
}

// nanargmin_flat_with_keepdims returns the flattened non-NaN minimum index as
// a tensor, optionally retaining the input rank with length-one dimensions.
pub fn (t &Tensor[T]) nanargmin_flat_with_keepdims[T](keepdims bool) !&Tensor[int] {
	index := t.nanargmin()!
	return flat_arg_index_tensor(index, t.rank(), keepdims)
}

fn flat_arg_index_tensor(index int, rank int, keepdims bool) &Tensor[int] {
	shape := if keepdims { []int{len: rank, init: 1} } else { []int{} }
	mut result := zeros[int](shape)
	result.set_nth(0, index)
	return result
}

// nanargmax_axis returns the index of the largest non-NaN value on axis.
// Set keepdims to retain the reduced axis as a length-one dimension.
pub fn (t &Tensor[T]) nanargmax_axis[T](axis int, keepdims bool) !&Tensor[int] {
	return nanarg_axis[T](t, axis, keepdims, true)
}

// nanargmin_axis returns the index of the smallest non-NaN value on axis.
// Set keepdims to retain the reduced axis as a length-one dimension.
pub fn (t &Tensor[T]) nanargmin_axis[T](axis int, keepdims bool) !&Tensor[int] {
	return nanarg_axis[T](t, axis, keepdims, false)
}

fn nanarg_axis[T](t &Tensor[T], axis int, keepdims bool, maximum bool) !&Tensor[int] {
	rank := t.rank()
	if rank == 0 {
		return error('NaN arg reduction requires a tensor with at least one dimension')
	}
	axis_index := if axis < 0 { axis + rank } else { axis }
	if axis_index < 0 || axis_index >= rank {
		return error('NaN arg reduction axis ${axis} out of bounds for rank ${rank}')
	}
	if t.shape[axis_index] == 0 {
		return error('NaN arg reduction cannot reduce an empty axis')
	}
	mut output_shape := []int{cap: rank}
	for dimension, size in t.shape {
		if dimension == axis_index {
			if keepdims {
				output_shape << 1
			}
		} else {
			output_shape << size
		}
	}
	if output_shape.len == 0 {
		output_shape = [1]
	}
	mut result := empty[int](output_shape, memory: .row_major)
	mut output_index := []int{len: output_shape.len}
	for output_flat in 0 .. result.size {
		mut remainder := output_flat
		for dimension := output_shape.len - 1; dimension >= 0; dimension-- {
			output_index[dimension] = remainder % output_shape[dimension]
			remainder /= output_shape[dimension]
		}
		mut input_index := []int{len: rank}
		mut output_dimension := 0
		for dimension in 0 .. rank {
			if dimension == axis_index {
				if keepdims {
					output_dimension++
				}
				continue
			}
			input_index[dimension] = output_index[output_dimension]
			output_dimension++
		}
		mut found := false
		mut best_value := t.get(input_index)
		mut best_index := 0
		for position in 0 .. t.shape[axis_index] {
			input_index[axis_index] = position
			value := t.get(input_index)
			if math.is_nan(f64(value)) {
				continue
			}
			if !found || (maximum && value > best_value) || (!maximum && value < best_value) {
				found = true
				best_value = value
				best_index = position
			}
		}
		if !found {
			return error('NaN arg reduction found a slice with no non-NaN values')
		}
		result.set_nth(output_flat, best_index)
	}
	return result
}

// cumsum returns the cumulative sum along the given axis.
// Only meaningful for numeric types; bool and string follow their respective + semantics.

// cumsum exposes this operation as part of the public API.

// cumsum exposes this operation as part of the public API.
// Axis normalization and shape-derived loop bounds keep the direct array
// accesses below within the input and output buffers for valid tensors.
@[direct_array_access; inline]
pub fn (t &Tensor[T]) cumsum[T](axis int) !&Tensor[T] {
	shape := t.shape
	rank := shape.len
	if rank == 0 {
		return error('cumsum: tensor has no dimensions')
	}
	mut na := axis
	if axis < 0 {
		na = axis + rank
	}
	if na < 0 || na >= rank {
		return error('cumsum: axis ${axis} out of bounds for shape ${shape}')
	}
	if t.strides.len != rank || t.size != size_from_shape(shape) {
		return error('cumsum: inconsistent tensor shape, strides, or size')
	}
	mut strides := []int{len: rank}
	strides[rank - 1] = 1
	for i := rank - 2; i >= 0; i-- {
		strides[i] = strides[i + 1] * shape[i + 1]
	}
	axis_stride := strides[na]
	n_axis := shape[na]
	mut result := zeros[T](shape)
	if result.size == 0 {
		return result
	}
	input_is_contiguous := t.is_row_major_contiguous()
	if input_is_contiguous && t.data.data.len < t.size {
		return error('cumsum: contiguous tensor storage is shorter than its size')
	}
	mut outer_idx := []int{len: rank}
	for {
		mut base_lin := 0
		for i := 0; i < rank; i++ {
			base_lin += outer_idx[i] * strides[i]
		}
		$if T is bool {
			mut acc := false
			for j := 0; j < n_axis; j++ {
				lin := base_lin + j * axis_stride
				value := if input_is_contiguous { t.data.data[lin] } else { t.get_nth(lin) }
				acc = acc || value
				result.data.data[lin] = acc
			}
		} $else $if T is string {
			mut acc := ''
			for j := 0; j < n_axis; j++ {
				lin := base_lin + j * axis_stride
				value := if input_is_contiguous { t.data.data[lin] } else { t.get_nth(lin) }
				acc = acc + value
				result.data.data[lin] = acc
			}
		} $else {
			mut acc := cast[T](0)
			for j := 0; j < n_axis; j++ {
				lin := base_lin + j * axis_stride
				value := if input_is_contiguous { t.data.data[lin] } else { t.get_nth(lin) }
				acc = acc + value
				result.data.data[lin] = acc
			}
		}
		mut done := true
		for i := rank - 1; i >= 0; i-- {
			if i == na {
				continue
			}
			outer_idx[i]++
			if outer_idx[i] < shape[i] {
				done = false
				break
			}
			outer_idx[i] = 0
		}
		if done {
			break
		}
	}
	return result
}

// cumprod returns the cumulative product along the given axis.
// Only meaningful for numeric types; bool follows && semantics.

// cumprod exposes this operation as part of the public API.

// cumprod exposes this operation as part of the public API.
// Axis normalization and shape-derived loop bounds keep the direct array
// accesses below within the input and output buffers for valid tensors.
@[direct_array_access; inline]
pub fn (t &Tensor[T]) cumprod[T](axis int) !&Tensor[T] {
	shape := t.shape
	rank := shape.len
	if rank == 0 {
		return error('cumprod: tensor has no dimensions')
	}
	mut na := axis
	if axis < 0 {
		na = axis + rank
	}
	if na < 0 || na >= rank {
		return error('cumprod: axis ${axis} out of bounds for shape ${shape}')
	}
	if t.strides.len != rank || t.size != size_from_shape(shape) {
		return error('cumprod: inconsistent tensor shape, strides, or size')
	}
	mut strides := []int{len: rank}
	strides[rank - 1] = 1
	for i := rank - 2; i >= 0; i-- {
		strides[i] = strides[i + 1] * shape[i + 1]
	}
	axis_stride := strides[na]
	n_axis := shape[na]
	mut result := zeros[T](shape)
	if result.size == 0 {
		return result
	}
	input_is_contiguous := t.is_row_major_contiguous()
	if input_is_contiguous && t.data.data.len < t.size {
		return error('cumprod: contiguous tensor storage is shorter than its size')
	}
	mut outer_idx := []int{len: rank}
	for {
		mut base_lin := 0
		for i := 0; i < rank; i++ {
			base_lin += outer_idx[i] * strides[i]
		}
		$if T is bool {
			mut acc := true
			for j := 0; j < n_axis; j++ {
				lin := base_lin + j * axis_stride
				value := if input_is_contiguous { t.data.data[lin] } else { t.get_nth(lin) }
				acc = acc && value
				result.data.data[lin] = acc
			}
		} $else $if T is string {
			// cumprod on string is not meaningful; return zeros (empty strings)
			_ = n_axis
		} $else {
			mut acc := cast[T](1)
			for j := 0; j < n_axis; j++ {
				lin := base_lin + j * axis_stride
				value := if input_is_contiguous { t.data.data[lin] } else { t.get_nth(lin) }
				acc = acc * value
				result.data.data[lin] = acc
			}
		}
		mut done := true
		for i := rank - 1; i >= 0; i-- {
			if i == na {
				continue
			}
			outer_idx[i]++
			if outer_idx[i] < shape[i] {
				done = false
				break
			}
			outer_idx[i] = 0
		}
		if done {
			break
		}
	}
	return result
}

// cumsum_as computes a cumulative sum using an explicitly selected output
// accumulator type. This is useful when the input type has insufficient
// precision or range for the running total.
pub fn (t &Tensor[T]) cumsum_as[U](axis int) !&Tensor[U] {
	shape := t.shape
	rank := shape.len
	if rank == 0 {
		return error('cumsum_as: tensor has no dimensions')
	}
	na := if axis < 0 { axis + rank } else { axis }
	if na < 0 || na >= rank {
		return error('cumsum_as: axis ${axis} out of bounds for shape ${shape}')
	}
	mut strides := []int{len: rank}
	strides[rank - 1] = 1
	for i := rank - 2; i >= 0; i-- {
		strides[i] = strides[i + 1] * shape[i + 1]
	}
	axis_stride := strides[na]
	n_axis := shape[na]
	mut result := zeros[U](shape)
	if result.size == 0 {
		return result
	}
	input_is_contiguous := t.is_row_major_contiguous()
	mut outer_idx := []int{len: rank}
	for {
		mut base_lin := 0
		for i := 0; i < rank; i++ {
			base_lin += outer_idx[i] * strides[i]
		}
		mut acc := cast[U](0)
		for j := 0; j < n_axis; j++ {
			lin := base_lin + j * axis_stride
			value := if input_is_contiguous { t.data.data[lin] } else { t.get_nth(lin) }
			acc += cast[U](value)
			result.data.data[lin] = acc
		}
		mut done := true
		for i := rank - 1; i >= 0; i-- {
			if i == na {
				continue
			}
			outer_idx[i]++
			if outer_idx[i] < shape[i] {
				done = false
				break
			}
			outer_idx[i] = 0
		}
		if done {
			break
		}
	}
	return result
}

// cumprod_as computes a cumulative product using an explicitly selected
// output accumulator type.
pub fn (t &Tensor[T]) cumprod_as[U](axis int) !&Tensor[U] {
	shape := t.shape
	rank := shape.len
	if rank == 0 {
		return error('cumprod_as: tensor has no dimensions')
	}
	na := if axis < 0 { axis + rank } else { axis }
	if na < 0 || na >= rank {
		return error('cumprod_as: axis ${axis} out of bounds for shape ${shape}')
	}
	mut strides := []int{len: rank}
	strides[rank - 1] = 1
	for i := rank - 2; i >= 0; i-- {
		strides[i] = strides[i + 1] * shape[i + 1]
	}
	axis_stride := strides[na]
	n_axis := shape[na]
	mut result := zeros[U](shape)
	if result.size == 0 {
		return result
	}
	input_is_contiguous := t.is_row_major_contiguous()
	mut outer_idx := []int{len: rank}
	for {
		mut base_lin := 0
		for i := 0; i < rank; i++ {
			base_lin += outer_idx[i] * strides[i]
		}
		mut acc := cast[U](1)
		for j := 0; j < n_axis; j++ {
			lin := base_lin + j * axis_stride
			value := if input_is_contiguous { t.data.data[lin] } else { t.get_nth(lin) }
			acc *= cast[U](value)
			result.data.data[lin] = acc
		}
		mut done := true
		for i := rank - 1; i >= 0; i-- {
			if i == na {
				continue
			}
			outer_idx[i]++
			if outer_idx[i] < shape[i] {
				done = false
				break
			}
			outer_idx[i] = 0
		}
		if done {
			break
		}
	}
	return result
}

// cumsum_flat computes a cumulative sum over the tensor's logical row-major
// order and returns a one-dimensional tensor. This is the flattened form of
// NumPy's cumsum with axis=None.
pub fn (t &Tensor[T]) cumsum_flat[T]() !&Tensor[T] {
	return t.cumsum_flat_as[T]()
}

// cumsum_flat_as computes a flattened cumulative sum with an explicit output
// accumulator type.
pub fn (t &Tensor[T]) cumsum_flat_as[U]() !&Tensor[U] {
	return cumulative_flat_as[T, U](t, false)
}

// cumprod_flat computes a cumulative product over the tensor's logical
// row-major order and returns a one-dimensional tensor. This is the flattened
// form of NumPy's cumprod with axis=None.
pub fn (t &Tensor[T]) cumprod_flat[T]() !&Tensor[T] {
	return t.cumprod_flat_as[T]()
}

// cumprod_flat_as computes a flattened cumulative product with an explicit
// output accumulator type.
pub fn (t &Tensor[T]) cumprod_flat_as[U]() !&Tensor[U] {
	return cumulative_flat_as[T, U](t, true)
}

fn cumulative_flat_as[T, U](t &Tensor[T], product bool) !&Tensor[U] {
	if t.size != size_from_shape(t.shape) || (t.shape.len > 0 && t.strides.len != t.shape.len) {
		return error('flattened cumulative operation: inconsistent tensor shape, strides, or size')
	}
	input_is_contiguous := t.is_row_major_contiguous()
	if input_is_contiguous && t.data.data.len < t.size {
		return error('flattened cumulative operation: contiguous tensor storage is shorter than its size')
	}
	mut result := zeros[U]([t.size], TensorData{})
	$if U is bool {
		mut acc := if product { true } else { false }
		for i in 0 .. t.size {
			value := cast[U](if input_is_contiguous { t.data.data[i] } else { t.get_nth(i) })
			if product {
				acc = acc && value
			} else {
				acc = acc || value
			}
			result.data.data[i] = acc
		}
	} $else $if U is string {
		if !product {
			mut acc := ''
			for i in 0 .. t.size {
				value := cast[U](if input_is_contiguous { t.data.data[i] } else { t.get_nth(i) })
				acc += value
				result.data.data[i] = acc
			}
		}
	} $else {
		mut acc := if product { cast[U](1) } else { cast[U](0) }
		for i in 0 .. t.size {
			value := cast[U](if input_is_contiguous { t.data.data[i] } else { t.get_nth(i) })
			if product {
				acc *= value
			} else {
				acc += value
			}
			result.data.data[i] = acc
		}
	}
	return result
}

// nancumsum returns the cumulative sum along an axis, treating NaN inputs as
// zero while preserving the input element type.
pub fn (t &Tensor[T]) nancumsum[T](axis int) !&Tensor[T] {
	return t.nancumsum_as[T](axis)
}

// nancumsum_as selects the accumulator and output type for an axis scan.
pub fn (t &Tensor[T]) nancumsum_as[U](axis int) !&Tensor[U] {
	return nan_cumulative_axis_as[T, U](t, axis, false)
}

// nancumprod returns the cumulative product along an axis, treating NaN inputs
// as one while preserving the input element type.
pub fn (t &Tensor[T]) nancumprod[T](axis int) !&Tensor[T] {
	return t.nancumprod_as[T](axis)
}

// nancumprod_as selects the accumulator and output type for an axis scan.
pub fn (t &Tensor[T]) nancumprod_as[U](axis int) !&Tensor[U] {
	return nan_cumulative_axis_as[T, U](t, axis, true)
}

// nancumsum_flat returns a one-dimensional cumulative sum in logical row-major
// order, treating NaN inputs as zero.
pub fn (t &Tensor[T]) nancumsum_flat[T]() !&Tensor[T] {
	return t.nancumsum_flat_as[T]()
}

// nancumsum_flat_as selects the accumulator and output type for a flattened
// NaN-aware cumulative sum.
pub fn (t &Tensor[T]) nancumsum_flat_as[U]() !&Tensor[U] {
	return nan_cumulative_flat_as[T, U](t, false)
}

// nancumprod_flat returns a one-dimensional cumulative product in logical
// row-major order, treating NaN inputs as one.
pub fn (t &Tensor[T]) nancumprod_flat[T]() !&Tensor[T] {
	return t.nancumprod_flat_as[T]()
}

// nancumprod_flat_as selects the accumulator and output type for a flattened
// NaN-aware cumulative product.
pub fn (t &Tensor[T]) nancumprod_flat_as[U]() !&Tensor[U] {
	return nan_cumulative_flat_as[T, U](t, true)
}

@[direct_array_access]
fn nan_cumulative_axis_as[T, U](t &Tensor[T], axis int, product bool) !&Tensor[U] {
	shape := t.shape
	rank := shape.len
	if rank == 0 {
		return error('NaN-aware cumulative operation requires a tensor with dimensions')
	}
	na := if axis < 0 { axis + rank } else { axis }
	if na < 0 || na >= rank {
		return error('NaN-aware cumulative axis ${axis} out of bounds for shape ${shape}')
	}
	if t.strides.len != rank || t.size != size_from_shape(shape) {
		return error('NaN-aware cumulative operation: inconsistent tensor shape, strides, or size')
	}
	mut strides := []int{len: rank}
	strides[rank - 1] = 1
	for i := rank - 2; i >= 0; i-- {
		strides[i] = strides[i + 1] * shape[i + 1]
	}
	axis_stride := strides[na]
	n_axis := shape[na]
	mut result := zeros[U](shape)
	if result.size == 0 {
		return result
	}
	input_is_contiguous := t.is_row_major_contiguous()
	if input_is_contiguous && t.data.data.len < t.size {
		return error('NaN-aware cumulative operation: contiguous storage is shorter than its size')
	}
	mut outer_idx := []int{len: rank}
	for {
		mut base_lin := 0
		for i in 0 .. rank {
			base_lin += outer_idx[i] * strides[i]
		}
		$if U is bool {
			mut acc := if product { true } else { false }
			for j in 0 .. n_axis {
				lin := base_lin + j * axis_stride
				value := if input_is_contiguous { t.data.data[lin] } else { t.get_nth(lin) }
				if cumulative_value_is_nan[T](value) {
					result.data.data[lin] = acc
					continue
				}
				converted := cast[U](value)
				acc = if product { acc && converted } else { acc || converted }
				result.data.data[lin] = acc
			}
		} $else $if U is string {
			if !product {
				mut acc := ''
				for j in 0 .. n_axis {
					lin := base_lin + j * axis_stride
					value := if input_is_contiguous { t.data.data[lin] } else { t.get_nth(lin) }
					if cumulative_value_is_nan[T](value) {
						result.data.data[lin] = acc
						continue
					}
					acc += cast[U](value)
					result.data.data[lin] = acc
				}
			}
		} $else {
			mut acc := if product { cast[U](1) } else { cast[U](0) }
			for j in 0 .. n_axis {
				lin := base_lin + j * axis_stride
				value := if input_is_contiguous { t.data.data[lin] } else { t.get_nth(lin) }
				if cumulative_value_is_nan[T](value) {
					result.data.data[lin] = acc
					continue
				}
				converted := cast[U](value)
				if product {
					acc *= converted
				} else {
					acc += converted
				}
				result.data.data[lin] = acc
			}
		}
		mut done := true
		for i := rank - 1; i >= 0; i-- {
			if i == na {
				continue
			}
			outer_idx[i]++
			if outer_idx[i] < shape[i] {
				done = false
				break
			}
			outer_idx[i] = 0
		}
		if done {
			break
		}
	}
	return result
}

@[direct_array_access]
fn nan_cumulative_flat_as[T, U](t &Tensor[T], product bool) !&Tensor[U] {
	if t.size != size_from_shape(t.shape) || (t.shape.len > 0 && t.strides.len != t.shape.len) {
		return error('flattened NaN-aware cumulative operation: inconsistent tensor shape, strides, or size')
	}
	input_is_contiguous := t.is_row_major_contiguous()
	if input_is_contiguous && t.data.data.len < t.size {
		return error('flattened NaN-aware cumulative operation: contiguous storage is shorter than its size')
	}
	mut result := zeros[U]([t.size], TensorData{})
	$if U is bool {
		mut acc := if product { true } else { false }
		for i in 0 .. t.size {
			value := if input_is_contiguous { t.data.data[i] } else { t.get_nth(i) }
			if cumulative_value_is_nan[T](value) {
				result.data.data[i] = acc
				continue
			}
			converted := cast[U](value)
			acc = if product { acc && converted } else { acc || converted }
			result.data.data[i] = acc
		}
	} $else $if U is string {
		if !product {
			mut acc := ''
			for i in 0 .. t.size {
				value := if input_is_contiguous { t.data.data[i] } else { t.get_nth(i) }
				if cumulative_value_is_nan[T](value) {
					result.data.data[i] = acc
					continue
				}
				acc += cast[U](value)
				result.data.data[i] = acc
			}
		}
	} $else {
		mut acc := if product { cast[U](1) } else { cast[U](0) }
		for i in 0 .. t.size {
			value := if input_is_contiguous { t.data.data[i] } else { t.get_nth(i) }
			if cumulative_value_is_nan[T](value) {
				result.data.data[i] = acc
				continue
			}
			converted := cast[U](value)
			if product {
				acc *= converted
			} else {
				acc += converted
			}
			result.data.data[i] = acc
		}
	}
	return result
}

fn cumulative_value_is_nan[T](value T) bool {
	$if T is f32 || T is f64 {
		return math.is_nan(f64(value))
	} $else {
		return false
	}
}


// nancumsum returns the cumulative sum along the last axis, treating NaN as
// zero, matching NumPy's `numpy.nancumsum`.
pub fn nancumsum(t &Tensor[f64]) !&Tensor[f64] {
	flat := t.flatten()!.to_array()
	mut result := []f64{len: flat.len}
	mut acc := 0.0
	for i, value in flat {
		if !math.is_nan(value) {
			acc += value
		}
		result[i] = acc
	}
	return from_array[f64](result, t.shape)
}

// nancumprod returns the cumulative product along the last axis, treating NaN
// as one, matching NumPy's `numpy.nancumprod`.
pub fn nancumprod(t &Tensor[f64]) !&Tensor[f64] {
	flat := t.flatten()!.to_array()
	mut result := []f64{len: flat.len}
	mut acc := 1.0
	for i, value in flat {
		if !math.is_nan(value) {
			acc *= value
		}
		result[i] = acc
	}
	return from_array[f64](result, t.shape)
}

// cummax returns the cumulative maximum along the last axis, matching
// NumPy's `numpy.maximum.accumulate`.
pub fn cummax[T](t &Tensor[T]) !&Tensor[T] {
	flat := t.flatten()!.to_array()
	if flat.len == 0 {
		return from_array[T](flat, t.shape)
	}
	mut result := []T{len: flat.len}
	result[0] = flat[0]
	for i in 1 .. flat.len {
		result[i] = if flat[i] > result[i - 1] { flat[i] } else { result[i - 1] }
	}
	return from_array[T](result, t.shape)
}

// cummin returns the cumulative minimum along the last axis, matching
// NumPy's `numpy.minimum.accumulate`.
pub fn cummin[T](t &Tensor[T]) !&Tensor[T] {
	flat := t.flatten()!.to_array()
	if flat.len == 0 {
		return from_array[T](flat, t.shape)
	}
	mut result := []T{len: flat.len}
	result[0] = flat[0]
	for i in 1 .. flat.len {
		result[i] = if flat[i] < result[i - 1] { flat[i] } else { result[i - 1] }
	}
	return from_array[T](result, t.shape)
}
