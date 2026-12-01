module vtl

// diff computes the n-th discrete difference along an axis. Negative axes
// count from the end, and n=0 returns a row-major copy of the input.
pub fn diff[T](t &Tensor[T], n int, axis int) !&Tensor[T] {
	if n < 0 {
		return error('diff: n must be non-negative')
	}
	if t.rank() == 0 {
		return error('diff: input must have at least one dimension')
	}
	axis_index := if axis < 0 { axis + t.rank() } else { axis }
	if axis_index < 0 || axis_index >= t.rank() {
		return error('diff: axis ${axis} out of bounds for rank ${t.rank()}')
	}
	mut result := t.copy(.row_major)
	for _ in 0 .. n {
		mut output_shape := result.shape.clone()
		output_shape[axis_index] = if result.shape[axis_index] > 0 {
			result.shape[axis_index] - 1
		} else {
			0
		}
		mut output := []T{len: size_from_shape(output_shape)}
		for flat_index in 0 .. output.len {
			mut index := []int{len: output_shape.len}
			mut remainder := flat_index
			for dimension := output_shape.len - 1; dimension >= 0; dimension-- {
				index[dimension] = remainder % output_shape[dimension]
				remainder /= output_shape[dimension]
			}
			first := result.get(index)
			index[axis_index]++
			second := result.get(index)
			output[flat_index] = second - first
		}
		result = from_array[T](output, output_shape)!
	}
	return result
}

// ediff1d computes consecutive differences between the elements of a flattened
// array. Optional `to_begin` and `to_end` slices are prepended and appended to
// the result, matching NumPy's `numpy.ediff1d`.
pub fn ediff1d[T](t &Tensor[T], to_begin ?[]T, to_end ?[]T) !&Tensor[T] {
	flat := t.flatten()!
	mut diffs := []T{}
	if flat.size() > 1 {
		for i in 1 .. flat.size() {
			diffs << flat.get_nth(i) - flat.get_nth(i - 1)
		}
	}
	mut begin := []T{}
	if v := to_begin {
		begin = v.clone()
	}
	mut end := []T{}
	if v := to_end {
		end = v.clone()
	}
	mut output := []T{}
	output << begin
	output << diffs
	output << end
	return from_1d[T](output)
}
