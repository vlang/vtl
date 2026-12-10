module vtl

import math

// MeshgridIndexing controls the dimension order used by meshgrid_n.
pub enum MeshgridIndexing {
	xy
	ij
}

// CreationOptions carries the runtime options shared by the validated root
// creation helpers. The element type remains a generic type argument, so there
// is no runtime dtype option.
@[params]
pub struct CreationOptions {
pub:
	device string       = 'cpu'
	memory MemoryFormat = .row_major
}

// validate_creation_device accepts the only device available for root tensor
// creation. Backend tensors must be created through their backend APIs, never
// through a silent fallback.
pub fn validate_creation_device(device string) ! {
	if device != 'cpu' {
		return error('creation: device ${device} is not available for tensor creation; use cpu or a backend-specific API')
	}
}

// validate_creation_shape rejects negative dimensions and shapes whose element
// count or byte size would overflow int during allocation. Zero-sized
// dimensions are allowed.
pub fn validate_creation_shape[T](shape []int) ! {
	mut count := 1
	for dim in shape {
		if dim < 0 {
			return error('creation: shape dimensions must be non-negative')
		}
		if dim == 0 {
			continue
		}
		if count > max_int / dim {
			return error('creation: shape product overflows the maximum tensor size')
		}
		count *= dim
	}
	if count > max_int / sizeof(T) {
		return error('creation: shape byte size overflows the maximum tensor size')
	}
}

// validate_creation_options validates the device and the shape together before
// a validated creation call allocates storage.
pub fn validate_creation_options[T](options CreationOptions, shape []int) ! {
	validate_creation_device(options.device)!
	validate_creation_shape[T](shape)!
}

// zeros_on creates a zero-filled tensor after validating its creation options.
pub fn zeros_on[T](shape []int, options CreationOptions) !&Tensor[T] {
	validate_creation_options[T](options, shape)!
	return zeros[T](shape, TensorData{ memory: options.memory })
}

// ones_on creates a one-filled tensor after validating its creation options.
pub fn ones_on[T](shape []int, options CreationOptions) !&Tensor[T] {
	validate_creation_options[T](options, shape)!
	return ones[T](shape, TensorData{ memory: options.memory })
}

// full_on creates a filled tensor after validating its creation options.
pub fn full_on[T](shape []int, value T, options CreationOptions) !&Tensor[T] {
	validate_creation_options[T](options, shape)!
	return full[T](shape, value, TensorData{ memory: options.memory })
}

// meshgrid builds dense two-dimensional XY coordinate grids from two vectors.
// The output shape is [len(y), len(x)], matching NumPy's default indexing="xy".
pub fn meshgrid[T](x &Tensor[T], y &Tensor[T], params TensorData) !(&Tensor[T], &Tensor[T]) {
	if x.rank() != 1 || y.rank() != 1 {
		return error('meshgrid expects two one-dimensional tensors')
	}
	shape := [y.size(), x.size()]
	mut x_grid := empty[T](shape, params)
	mut y_grid := empty[T](shape, params)
	for row in 0 .. y.size() {
		for col in 0 .. x.size() {
			x_grid.set([row, col], x.get_nth(col))
			y_grid.set([row, col], y.get_nth(row))
		}
	}
	return x_grid, y_grid
}

// meshgrid_n builds one dense coordinate tensor for each one-dimensional
// input. With `xy`, the first two dimensions are swapped, matching NumPy's
// default indexing convention. `ij` preserves the input axis order.
pub fn meshgrid_n[T](vectors []&Tensor[T], indexing MeshgridIndexing, params TensorData) ![]&Tensor[T] {
	if vectors.len == 0 {
		return error('meshgrid_n expects at least one vector')
	}
	mut shape := []int{cap: vectors.len}
	for vector in vectors {
		if vector.rank() != 1 {
			return error('meshgrid_n expects one-dimensional tensors')
		}
		shape << vector.size()
	}
	if indexing == .xy && shape.len > 1 {
		first_dimension := shape[0]
		shape[0] = shape[1]
		shape[1] = first_dimension
	}
	mut has_zero_dimension := false
	for dimension in shape {
		if dimension < 0 {
			return error('meshgrid_n dimensions must be non-negative')
		}
		if dimension == 0 {
			has_zero_dimension = true
		}
	}
	mut total_size := 0
	if !has_zero_dimension {
		total_size = 1
		for dimension in shape {
			if total_size > max_int / dimension {
				return error('meshgrid_n output shape overflows the maximum tensor size')
			}
			total_size *= dimension
		}
	}
	mut grids := []&Tensor[T]{cap: vectors.len}
	for _ in vectors {
		grids << empty[T](shape, params)
	}
	for flat_index in 0 .. total_size {
		mut output_index := []int{len: shape.len}
		mut remainder := flat_index
		for axis := shape.len - 1; axis >= 0; axis-- {
			output_index[axis] = remainder % shape[axis]
			remainder /= shape[axis]
		}
		for axis, vector in vectors {
			input_axis := if indexing == .xy && vectors.len > 1 {
				if axis == 0 {
					1
				} else if axis == 1 {
					0
				} else {
					axis
				}
			} else {
				axis
			}
			grids[axis].set(output_index, vector.get_nth(output_index[input_axis]))
		}
	}
	return grids
}

// VandermondeData configures the column count and power order used by vander.
@[params]
pub struct VandermondeData {
pub:
	n          int = -1
	increasing bool
	memory     MemoryFormat = .row_major
}

// vander returns a Vandermonde matrix built from a one-dimensional input.
// The default column count is input.size; powers descend by default and
// increase when requested, matching NumPy's vander convention. T must be a
// numeric element type.
@[direct_array_access]
pub fn vander[T](input &Tensor[T], params VandermondeData) !&Tensor[T] {
	if input.rank() != 1 {
		return error('vander expects a one-dimensional input')
	}
	if params.n < -1 {
		return error('vander n must be non-negative')
	}
	columns := if params.n == -1 { input.size } else { params.n }
	if columns > 0 && input.size > max_int / columns {
		return error('vander output shape overflows the maximum tensor size')
	}
	mut result := empty[T]([input.size, columns], memory: params.memory)
	for row in 0 .. input.size {
		value := input.get_nth(row)
		mut power := cast[T](1)
		if params.increasing {
			for column in 0 .. columns {
				result.data.data[row * result.strides[0] + column * result.strides[1]] = power
				power *= value
			}
		} else {
			for column := columns - 1; column >= 0; column-- {
				result.data.data[row * result.strides[0] + column * result.strides[1]] = power
				power *= value
			}
		}
	}
	return result
}

// empty returns a new Tensor of given shape and type, without initializing entries

// empty exposes this operation as part of the public API.

// empty exposes this operation as part of the public API.
@[inline]
pub fn empty[T](shape []int, params TensorData) &Tensor[T] {
	return tensor[T](cast[T](0), shape, params)
}

// empty_like returns a new Tensor of given shape and type as a given Tensor

// empty_like exposes this operation as part of the public API.

// empty_like exposes this operation as part of the public API.
@[inline]
pub fn empty_like[T](t &Tensor[T]) &Tensor[T] {
	return tensor_like[T](t)
}

// identity returns an array is a square array with ones on the main diagonal

// identity exposes this operation as part of the public API.

// identity exposes this operation as part of the public API.
@[inline]
pub fn identity[T](n int, params TensorData) &Tensor[T] {
	return eye[T](n, n, 0, params)
}

// one_hot encodes integer class indices as rows of a one-hot matrix. The
// output shape is indices.shape followed by num_classes; every index must be
// in [0, num_classes). An empty index tensor returns an empty tensor with the
// corresponding trailing class dimension.
pub fn one_hot(indices &Tensor[int], num_classes int, params TensorData) !&Tensor[int] {
	if num_classes <= 0 {
		return error('one_hot num_classes must be positive')
	}
	if indices.size > max_int / num_classes {
		return error('one_hot output size overflows the maximum tensor size')
	}
	mut output_shape := indices.shape.clone()
	output_shape << num_classes
	for flat_index in 0 .. indices.size {
		class_index := indices.get_nth(flat_index)
		if class_index < 0 || class_index >= num_classes {
			return error('one_hot class index ${class_index} is outside [0, ${num_classes})')
		}
	}
	mut result := zeros[int](output_shape, params)
	for flat_index in 0 .. indices.size {
		class_index := indices.get_nth(flat_index)
		result.set_nth(flat_index * num_classes + class_index, 1)
	}
	return result
}

// eye returns a 2D array with ones on the diagonal and zeros elsewhere
pub fn eye[T](m int, n int, k int, params TensorData) &Tensor[T] {
	mut ret := zeros[T]([m, n], params)
	for i in 0 .. m {
		for j in 0 .. n {
			if i == j - k {
				ret.set([i, j], cast[T](1))
			}
		}
	}
	return ret
}

// zeros returns a new tensor of a given shape and type, filled with zeros

// zeros exposes this operation as part of the public API.

// zeros exposes this operation as part of the public API.
@[inline]
pub fn zeros[T](shape []int, params TensorData) &Tensor[T] {
	return tensor[T](cast[T](0), shape, params)
}

// zeros_like returns a new Tensor of given shape and type as a given Tensor, filled with zeros

// zeros_like exposes this operation as part of the public API.

// zeros_like exposes this operation as part of the public API.
@[inline]
pub fn zeros_like[T](t &Tensor[T]) &Tensor[T] {
	return tensor_like[T](t)
}

// ones returns a new tensor of a given shape and type, filled with ones

// ones exposes this operation as part of the public API.

// ones exposes this operation as part of the public API.
@[inline]
pub fn ones[T](shape []int, params TensorData) &Tensor[T] {
	return full[T](shape, cast[T](1), params)
}

// ones_like returns a new tensor of a given shape and type, filled with ones

// ones_like exposes this operation as part of the public API.

// ones_like exposes this operation as part of the public API.
@[inline]
pub fn ones_like[T](t &Tensor[T]) &Tensor[T] {
	return full_like[T](t, cast[T](1))
}

// full returns a new tensor of a given shape and type, filled with the given value

// full exposes this operation as part of the public API.

// full exposes this operation as part of the public API.
@[inline]
pub fn full[T](shape []int, val T, params TensorData) &Tensor[T] {
	return tensor[T](val, shape, params)
}

// full_like returns a new tensor of the same shape and type as a given Tensor filled with a given val
pub fn full_like[T](t &Tensor[T], val T) &Tensor[T] {
	mut tensor := tensor_like[T](t)
	tensor.fill(val)
	return tensor
}

// range returns values in [from, to), or an empty tensor when to <= from.
pub fn range[T](from int, to int, params TensorData) &Tensor[T] {
	if to <= from {
		return empty[T]([0], params)
	}
	if from < 0 && to > max_int + from {
		panic('range output size exceeds the maximum tensor size')
	}
	mut res := empty[T]([to - from], params)
	mut index := 0
	for val in from .. to {
		res.set([index], cast[T](val))
		index++
	}
	return res
}

// arange returns evenly spaced values in the half-open interval [start, stop).
// The direction of step determines whether the result is ascending or descending.
pub fn arange[T](start f64, stop f64, step f64, params TensorData) !&Tensor[T] {
	if !math.is_finite(start) || !math.is_finite(stop) || !math.is_finite(step) || step == 0.0 {
		return error('arange start, stop, and non-zero step must be finite')
	}
	mut count := 0
	if step > 0.0 && start < stop {
		count_f64 := math.ceil((stop - start) / step)
		if count_f64 >= f64(max_int) {
			return error('arange result is too large')
		}
		count = int(count_f64)
	} else if step < 0.0 && start > stop {
		count_f64 := math.ceil((stop - start) / step)
		if count_f64 >= f64(max_int) {
			return error('arange result is too large')
		}
		count = int(count_f64)
	}
	mut result := empty[T]([count], params)
	for i in 0 .. count {
		result.set([i], cast[T](start + f64(i) * step))
	}
	return result
}

// LinspaceData configures linspace's endpoint and output memory layout.
@[params]
pub struct LinspaceData {
pub:
	endpoint bool         = true
	memory   MemoryFormat = .row_major
}

// linspace returns `num` evenly spaced values between start and stop.
// The endpoint is included by default; set endpoint: false to exclude stop.
pub fn linspace[T](start f64, stop f64, num int, params LinspaceData) !&Tensor[T] {
	if num < 0 {
		return error('linspace num must be non-negative')
	}
	mut result := empty[T]([num], memory: params.memory)
	if num == 0 {
		return result
	}
	result.set([0], cast[T](start))
	if num == 1 {
		return result
	}
	denominator := if params.endpoint { num - 1 } else { num }
	step := (stop - start) / f64(denominator)
	for i in 1 .. num {
		result.set([i], cast[T](start + f64(i) * step))
	}
	if params.endpoint {
		result.set([num - 1], cast[T](stop))
	}
	return result
}

// LogspaceData configures logspace's endpoint, base, and output memory layout.
@[params]
pub struct LogspaceData {
pub:
	endpoint bool         = true
	base     f64          = 10.0
	memory   MemoryFormat = .row_major
}

// logspace returns `num` values spaced evenly on a logarithmic scale between
// base^start and base^stop. The endpoint is included by default.
pub fn logspace[T](start f64, stop f64, num int, params LogspaceData) !&Tensor[T] {
	if !math.is_finite(start) || !math.is_finite(stop) || !math.is_finite(params.base)
		|| params.base <= 0.0 {
		return error('logspace exponents and positive base must be finite')
	}
	if num < 0 {
		return error('logspace num must be non-negative')
	}
	mut result := empty[T]([num], memory: params.memory)
	if num == 0 {
		return result
	}
	result.set([0], cast[T](math.pow(params.base, start)))
	if num == 1 {
		return result
	}
	denominator := if params.endpoint { num - 1 } else { num }
	step := (stop - start) / f64(denominator)
	for i in 1 .. num {
		result.set([i], cast[T](math.pow(params.base, start + f64(i) * step)))
	}
	if params.endpoint {
		result.set([num - 1], cast[T](math.pow(params.base, stop)))
	}
	return result
}

// seq returns a Tensor containing values ranging from [0, to)

// seq exposes this operation as part of the public API.

// seq exposes this operation as part of the public API.
@[inline]
pub fn seq[T](n int, params TensorData) &Tensor[T] {
	return range[T](0, n, params)
}

// from_1d takes a one dimensional array of floating point values
// and returns a one dimensional Tensor if possible
pub fn from_1d[T](arr []T, params TensorData) !&Tensor[T] {
	return from_array[T](arr, [arr.len], params)
}

// from_2d takes a two-dimensional array and returns a Tensor if possible.
// Nested rows remain logical row-major values with either storage layout.

// from_2d exposes this operation as part of the public API.

// from_2d exposes this operation as part of the public API.
@[direct_array_access]
pub fn from_2d[T](a [][]T, params TensorData) !&Tensor[T] {
	if a.len == 0 {
		return error('from_2d requires at least one row')
	}
	columns := a[0].len
	mut arr := []T{cap: a.len * columns}
	for i in 0 .. a.len {
		if a[i].len != columns {
			return error('from_2d row ${i} has ${a[i].len} columns; expected ${columns}')
		}
		for j in 0 .. columns {
			arr << a[i][j]
		}
	}
	shape := [a.len, columns]
	row_major := from_array[T](arr, shape)!
	if params.memory == .col_major {
		return row_major.copy(.col_major)
	}
	return row_major
}

// geomspace returns `num` samples spaced evenly on a log scale, matching
// NumPy's `numpy.geomspace`. The endpoint is included unless `endpoint` is
// false. Start and stop must be non-zero and have the same sign.
pub fn geomspace[T](start f64, stop f64, num int, endpoint ?bool) !&Tensor[T] {
	if num < 0 {
		return error('geomspace: num must be non-negative')
	}
	if num == 0 {
		return empty[T]([num])
	}
	if start == 0.0 || stop == 0.0 || (start < 0.0) != (stop < 0.0) {
		return error('geomspace: start and stop must be non-zero and have the same sign')
	}
	mut include_end := true
	if v := endpoint {
		include_end = v
	}
	mut result := empty[T]([num])
	result.set([0], cast[T](start))
	if num == 1 {
		return result
	}
	denominator := if include_end { num - 1 } else { num }
	ratio := math.pow(stop / start, 1.0 / f64(denominator))
	for i in 1 .. num {
		result.set([i], cast[T](start * math.pow(ratio, f64(i))))
	}
	if include_end {
		result.set([num - 1], cast[T](stop))
	}
	return result
}

// fromfunction constructs a tensor by calling `f` with per-axis coordinate
// arrays broadcast to `shape`, matching NumPy's `numpy.fromfunction`.
pub fn fromfunction[T](f fn (coords []&Tensor[int]) !&Tensor[T], shape []int) !&Tensor[T] {
	coords := indices_sparse(shape, TensorData{})!
	result := f(coords)!
	if result.shape.len != shape.len || result.shape != shape {
		return error('fromfunction: callback result shape must match the requested shape')
	}
	return result
}
