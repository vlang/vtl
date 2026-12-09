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

// gradient returns the one-dimensional gradient of `f` using central
// differences in the interior and one-sided differences at the boundaries.
// For two or more samples, the finite-difference scheme matches NumPy's
// `numpy.gradient` with uniform sample spacing (`dx`, default 1). NumPy rejects
// a single sample; here a single sample deliberately returns `[0.0]`, so callers
// must not rely on NumPy's input validation behavior.
pub fn gradient(f &Tensor[f64], dx ?f64) !&Tensor[f64] {
	mut spacing := 1.0
	if v := dx {
		spacing = v
	}
	flat := f.flatten()!.to_array()
	n := flat.len
	mut result := []f64{len: n}
	if n == 0 {
		return from_1d[f64](result)
	}
	if n == 1 {
		result[0] = 0.0
		return from_1d[f64](result)
	}
	result[0] = (flat[1] - flat[0]) / spacing
	result[n - 1] = (flat[n - 1] - flat[n - 2]) / spacing
	for i in 1 .. n - 1 {
		result[i] = (flat[i + 1] - flat[i - 1]) / (2.0 * spacing)
	}
	return from_1d[f64](result)
}

// diff_with computes the first discrete difference of a one-dimensional
// tensor, with optional `prepend` and `append` values added before and after
// the result, matching NumPy's `numpy.diff` with those arguments.
pub fn diff_with[T](t &Tensor[T], prepend ?&Tensor[T], append ?&Tensor[T]) !&Tensor[T] {
	if t.rank() != 1 {
		return error('diff_with: input must be one-dimensional')
	}
	values := t.flatten()!.to_array()
	mut out := []T{}
	if v := prepend {
		if v.rank() != 1 {
			return error('diff_with: prepend must be one-dimensional')
		}
		out << v.flatten()!.to_array()
	}
	if values.len > 1 {
		for i in 1 .. values.len {
			out << values[i] - values[i - 1]
		}
	}
	if v := append {
		if v.rank() != 1 {
			return error('diff_with: append must be one-dimensional')
		}
		out << v.flatten()!.to_array()
	}
	return from_1d[T](out)
}
