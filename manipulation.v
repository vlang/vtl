module vtl

// flip returns a copy of t with the selected axes reversed. With no axes, all
// axes are reversed, matching NumPy's flip default. Negative axes are accepted.
pub fn (t &Tensor[T]) flip[T](axes ...int) !&Tensor[T] {
	rank := t.rank()
	mut flip_axis := []bool{len: rank}
	if axes.len == 0 {
		for i in 0 .. rank {
			flip_axis[i] = true
		}
	} else {
		for axis in axes {
			mut normalized := axis
			if normalized < 0 {
				normalized += rank
			}
			if normalized < 0 || normalized >= rank {
				return error('flip: axis ${axis} out of bounds for tensor with ${rank} dimensions')
			}
			flip_axis[normalized] = !flip_axis[normalized]
		}
	}
	mut result := empty[T](t.shape, memory: t.memory)
	mut index := []int{len: rank}
	mut source_index := []int{len: rank}
	for linear in 0 .. t.size {
		mut remainder := linear
		for dim := rank - 1; dim >= 0; dim-- {
			index[dim] = remainder % t.shape[dim]
			remainder /= t.shape[dim]
		}
		for dim in 0 .. rank {
			source_index[dim] = if flip_axis[dim] {
				t.shape[dim] - 1 - index[dim]
			} else {
				index[dim]
			}
		}
		result.set_nth(linear, t.get(source_index))
	}
	return result
}

// fliplr returns a copy of `t` with the second axis reversed, matching NumPy's
// `numpy.fliplr`. It requires a tensor with at least two dimensions.
pub fn fliplr[T](t &Tensor[T]) !&Tensor[T] {
	if t.rank() < 2 {
		return error('fliplr: input must have at least two dimensions')
	}
	return t.flip(1)
}

// roll shifts values along the flattened tensor when axes is omitted. When
// axes are provided, the same shift is applied independently to each axis.
// Negative axes and shifts are accepted. The result is always a copy.
pub fn roll[T](t &Tensor[T], shift int, axes ...int) !&Tensor[T] {
	if axes.len == 0 {
		return roll_flat[T](t, shift)
	}
	return roll_axes[T](t, shift, axes)
}

// roll_flat circularly shifts the row-major logical values and preserves the
// original shape.
pub fn roll_flat[T](t &Tensor[T], shift int) !&Tensor[T] {
	mut result := empty[T](t.shape, memory: t.memory)
	if t.size == 0 {
		return result
	}
	mut normalized_shift := shift % t.size
	if normalized_shift < 0 {
		normalized_shift += t.size
	}
	for source in 0 .. t.size {
		destination := if source >= t.size - normalized_shift {
			source - (t.size - normalized_shift)
		} else {
			source + normalized_shift
		}
		result.set_nth(destination, t.get_nth[T](source))
	}
	return result
}

// roll_axes applies one scalar shift to each selected axis. Repeated axes
// accumulate their shifts, and an empty axis list leaves the tensor unchanged.
pub fn roll_axes[T](t &Tensor[T], shift int, axes []int) !&Tensor[T] {
	shifts := []int{len: axes.len, init: shift}
	return roll_shifts[T](t, shifts, axes)
}

// roll_shifts applies paired shifts and axes, accumulating repeated axes.
pub fn roll_shifts[T](t &Tensor[T], shifts []int, axes []int) !&Tensor[T] {
	if shifts.len != axes.len {
		return error('roll_shifts: shifts and axes must have the same length')
	}
	rank := t.rank()
	mut normalized_shifts := []int{len: rank}
	for i, axis in axes {
		normalized_axis := if axis < 0 { axis + rank } else { axis }
		if normalized_axis < 0 || normalized_axis >= rank {
			return error('roll_shifts: axis ${axis} out of bounds for tensor with ${rank} dimensions')
		}
		dimension := t.shape[normalized_axis]
		if dimension == 0 {
			continue
		}
		mut normalized_shift := shifts[i] % dimension
		if normalized_shift < 0 {
			normalized_shift += dimension
		}
		current_shift := normalized_shifts[normalized_axis]
		combined := current_shift + normalized_shift
		normalized_shifts[normalized_axis] = if combined >= dimension {
			combined - dimension
		} else {
			combined
		}
	}
	mut result := empty[T](t.shape, memory: t.memory)
	if t.size == 0 {
		return result
	}
	mut source_index := []int{len: rank}
	for source_flat in 0 .. t.size {
		mut remainder := source_flat
		for dim := rank - 1; dim >= 0; dim-- {
			source_index[dim] = remainder % t.shape[dim]
			remainder /= t.shape[dim]
		}
		mut destination_flat := 0
		for dim in 0 .. rank {
			destination := source_index[dim] + normalized_shifts[dim]
			wrapped := if destination >= t.shape[dim] {
				destination - t.shape[dim]
			} else {
				destination
			}
			destination_flat = destination_flat * t.shape[dim] + wrapped
		}
		result.set_nth(destination_flat, t.get(source_index))
	}
	return result
}

// repeat returns a copy with each value repeated the requested number of
// times. If axis is omitted the tensor is flattened first, matching NumPy.
pub fn repeat[T](t &Tensor[T], repeats int) !&Tensor[T] {
	if repeats < 0 {
		return error('repeat: repeats must be non-negative')
	}
	out_shape := [t.size * repeats]
	mut result := empty[T](out_shape, memory: t.memory)
	for i in 0 .. result.size {
		result.set_nth(i, t.get_nth(i / repeats))
	}
	return result
}

// repeat_axis repeats each value along axis and preserves the other dimensions.
pub fn repeat_axis[T](t &Tensor[T], repeats int, axis int) !&Tensor[T] {
	if repeats < 0 {
		return error('repeat_axis: repeats must be non-negative')
	}

	mut normalized_axis := axis
	if normalized_axis < 0 {
		normalized_axis += t.rank()
	}
	if normalized_axis < 0 || normalized_axis >= t.rank() {
		return error('repeat_axis: axis ${axis} out of bounds for tensor with ${t.rank()} dimensions')
	}
	mut out_shape := t.shape.clone()
	out_shape[normalized_axis] *= repeats
	mut result := empty[T](out_shape, memory: t.memory)
	mut index := []int{len: t.rank()}
	mut source_index := []int{len: t.rank()}
	for linear in 0 .. result.size {
		mut remainder := linear
		for dim := t.rank() - 1; dim >= 0; dim-- {
			index[dim] = remainder % out_shape[dim]
			remainder /= out_shape[dim]
		}
		for dim in 0 .. t.rank() {
			source_index[dim] = if dim == normalized_axis {
				index[dim] / repeats
			} else {
				index[dim]
			}
		}
		result.set_nth(linear, t.get(source_index))
	}
	return result
}

// tile repeats t as a block according to reps. Repetition dimensions align
// from the right; shorter reps are padded with ones on the left, as in NumPy.
pub fn tile[T](t &Tensor[T], reps []int) !&Tensor[T] {
	for repeat_count in reps {
		if repeat_count < 0 {
			return error('tile: repetitions must be non-negative')
		}
	}
	out_rank := if reps.len > t.rank() { reps.len } else { t.rank() }
	input_padding := out_rank - t.rank()
	repeat_padding := out_rank - reps.len
	mut out_shape := []int{len: out_rank, init: 1}
	for dim in 0 .. out_rank {
		input_dim := if dim < input_padding { 1 } else { t.shape[dim - input_padding] }
		repeat_count := if dim < repeat_padding { 1 } else { reps[dim - repeat_padding] }
		out_shape[dim] = input_dim * repeat_count
	}
	mut result := empty[T](out_shape, memory: t.memory)
	mut output_index := []int{len: out_rank}
	mut source_index := []int{len: t.rank()}
	for linear in 0 .. result.size {
		mut remainder := linear
		for dim := out_rank - 1; dim >= 0; dim-- {
			output_index[dim] = remainder % out_shape[dim]
			remainder /= out_shape[dim]
		}
		for dim in 0 .. t.rank() {
			source_index[dim] = output_index[dim + input_padding] % t.shape[dim]
		}
		result.set_nth(linear, t.get(source_index))
	}
	return result
}

// rot90 rotates a tensor counterclockwise by k quarter-turns in its first two
// dimensions, matching NumPy's default axes=(0, 1).
pub fn rot90[T](t &Tensor[T]) !&Tensor[T] {
	return rot90_axes[T](t, 1, [0, 1])
}

// rot90_k rotates in the first two dimensions by k counterclockwise quarter-turns.
pub fn rot90_k[T](t &Tensor[T], k int) !&Tensor[T] {
	return rot90_axes[T](t, k, [0, 1])
}

// rot90_axes rotates counterclockwise in the plane defined by two distinct axes.
pub fn rot90_axes[T](t &Tensor[T], k int, axes []int) !&Tensor[T] {
	if t.rank() < 2 {
		return error('rot90: tensor must have at least two dimensions')
	}
	if axes.len != 2 {
		return error('rot90: exactly two axes are required')
	}
	mut axis0 := axes[0]
	mut axis1 := axes[1]
	if axis0 < 0 {
		axis0 += t.rank()
	}
	if axis1 < 0 {
		axis1 += t.rank()
	}
	if axis0 < 0 || axis0 >= t.rank() || axis1 < 0 || axis1 >= t.rank() {
		return error('rot90: axes ${axes} out of bounds for tensor with ${t.rank()} dimensions')
	}
	if axis0 == axis1 {
		return error('rot90: axes must be different')
	}
	turns := ((k % 4) + 4) % 4
	mut out_shape := t.shape.clone()
	if turns % 2 == 1 {
		out_shape[axis0] = t.shape[axis1]
		out_shape[axis1] = t.shape[axis0]
	}
	mut result := empty[T](out_shape, memory: t.memory)
	mut output_index := []int{len: t.rank()}
	mut source_index := []int{len: t.rank()}
	for linear in 0 .. result.size {
		mut remainder := linear
		for dim := t.rank() - 1; dim >= 0; dim-- {
			output_index[dim] = remainder % out_shape[dim]
			remainder /= out_shape[dim]
			source_index[dim] = output_index[dim]
		}
		match turns {
			1 {
				source_index[axis0] = output_index[axis1]
				source_index[axis1] = t.shape[axis1] - 1 - output_index[axis0]
			}
			2 {
				source_index[axis0] = t.shape[axis0] - 1 - output_index[axis0]
				source_index[axis1] = t.shape[axis1] - 1 - output_index[axis1]
			}
			3 {
				source_index[axis0] = t.shape[axis0] - 1 - output_index[axis1]
				source_index[axis1] = output_index[axis0]
			}
			else {}
		}
		result.set_nth(linear, t.get(source_index))
	}
	return result
}

// insert returns a new one-dimensional tensor with `values` inserted into a
// flattened copy of `arr` before position `index`, matching NumPy's
// `numpy.insert` for a scalar index (axis=None).
pub fn insert[T](arr &Tensor[T], index int, values &Tensor[T]) !&Tensor[T] {
	flat := arr.flatten()!.to_array()
	n := flat.len
	mut pos := index
	if pos < 0 {
		pos += n
	}
	if pos < 0 {
		pos = 0
	}
	if pos > n {
		pos = n
	}
	vals := values.flatten()!.to_array()
	mut out := []T{}
	out << flat[..pos]
	out << vals
	out << flat[pos..]
	return from_1d[T](out)
}

// delete returns a new one-dimensional tensor with the elements at `indices`
// removed from a flattened copy of `arr`, matching NumPy's `numpy.delete` for
// axis=None.
pub fn delete[T](arr &Tensor[T], indices []int) !&Tensor[T] {
	flat := arr.flatten()!.to_array()
	n := flat.len
	mut skip := []bool{len: n}
	for idx in indices {
		mut pos := idx
		if pos < 0 {
			pos += n
		}
		if pos >= 0 && pos < n {
			skip[pos] = true
		}
	}
	mut out := []T{}
	for i in 0 .. n {
		if !skip[i] {
			out << flat[i]
		}
	}
	return from_1d[T](out)
}

// append returns a new one-dimensional tensor with `values` appended to a
// flattened copy of `arr`, matching NumPy's `numpy.append` (axis=None).
pub fn append[T](arr &Tensor[T], values &Tensor[T]) !&Tensor[T] {
	a := arr.flatten()!.to_array()
	v := values.flatten()!.to_array()
	mut out := []T{}
	out << a
	out << v
	return from_1d[T](out)
}

// flipud returns a copy of `t` with the first axis reversed, matching NumPy's
// `numpy.flipud`. One-dimensional input is reversed in place of axis 0.
pub fn flipud[T](t &Tensor[T]) !&Tensor[T] {
	return t.flip(0)
}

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

// ascontiguousarray returns a row-major contiguous copy of `t`, matching
// NumPy's `numpy.ascontiguousarray`. Non-contiguous views are materialized with
// the same logical values.
pub fn ascontiguousarray[T](t &Tensor[T]) &Tensor[T] {
	return t.copy(.row_major)
}

// asfortranarray returns a column-major contiguous copy of `t`, matching
// NumPy's `numpy.asfortranarray`.
pub fn asfortranarray[T](t &Tensor[T]) &Tensor[T] {
	return t.copy(.col_major)
}

// matrix_transpose transposes the last two axes of a tensor, matching NumPy's
// `numpy.matrix_transpose`. Inputs must have at least two dimensions.
pub fn matrix_transpose[T](t &Tensor[T]) !&Tensor[T] {
	rank := t.rank()
	if rank < 2 {
		return error('matrix_transpose: input must have at least two dimensions')
	}
	return t.swapaxes(rank - 2, rank - 1)
}
