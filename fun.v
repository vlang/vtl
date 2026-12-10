module vtl

import math

// apply applies a function to each element of a given Tensor
pub fn (mut t Tensor[T]) apply[T](f fn (x T, i []int) T) {
	mut iter := t.iterator()
	for {
		val, i := iter.next() or { break }
		next_val := f(val, i)
		t.set(i, next_val)
	}
}

// map maps a function to a given Tensor retuning a new Tensor with same shape
pub fn (t &Tensor[T]) map[T](f fn (x T, i []int) T) &Tensor[T] {
	mut ret := tensor_like[T](t)
	mut iter := t.iterator()
	for {
		val, i := iter.next() or { break }
		next_val := f(val, i)
		ret.set(i, next_val)
	}
	return ret
}

// map_values applies a value-only function to each element, without passing its
// multidimensional index. It uses direct linear access for contiguous
// row-major storage and falls back to map for views and non-contiguous tensors.
@[direct_array_access]
pub fn (t &Tensor[T]) map_values[T](f fn (x T) T) &Tensor[T] {
	if t.is_row_major_contiguous() && t.data.data.len == t.size {
		mut ret := tensor_like_overwrite[T](t)
		for i in 0 .. t.size {
			ret.data.data[i] = f(t.data.data[i])
		}
		return ret
	}
	return t.map(fn [f] [T](x T, _ []int) T {
		return f(x)
	})
}

// map_pair_values applies a value-only binary function with standard tensor
// broadcasting. Equal-shaped contiguous row-major tensors use direct linear
// access; broadcasting and non-contiguous inputs use nmap.
@[direct_array_access]
pub fn (a &Tensor[T]) map_pair_values[T](b &Tensor[T], f fn (x T, y T) T) !&Tensor[T] {
	if a.shape == b.shape && a.is_row_major_contiguous() && b.is_row_major_contiguous()
		&& a.data.data.len == a.size && b.data.data.len == b.size {
		mut ret := tensor_like_overwrite[T](a)
		for i in 0 .. a.size {
			ret.data.data[i] = f(a.data.data[i], b.data.data[i])
		}
		return ret
	}
	return a.nmap([b], fn [f] [T](xs []T, _ []int) T {
		return f(xs[0], xs[1])
	})
}

// reduce reduces a function to a given Tensor retuning a new aggregated value
pub fn (t &Tensor[T]) reduce[T](init T, f fn (acc T, x T, i []int) T) T {
	mut ret := init
	mut iter := t.iterator()
	for {
		val, i := iter.next() or { break }
		ret = f(ret, val, i)
	}
	return ret
}

// napply applies a function to each element of a given Tensor with params
pub fn (mut t Tensor[T]) napply[T](ts []&Tensor[T], f fn (xs []T, i []int) T) ! {
	mut iters, _ := t.iterators[T](ts)!
	for {
		vals, i := iters.next() or { break }
		val := f(vals, i)
		t.set(i, val)
	}
}

// nmap maps a function to a given list of Tensor retuning a new Tensor with same shape
pub fn (t &Tensor[T]) nmap[T](ts []&Tensor[T], f fn (xs []T, i []int) T) !&Tensor[T] {
	mut iters, shape := t.iterators[T](ts)!
	mut ret := tensor_like_with_shape[T](t, shape)
	for {
		vals, i := iters.next() or { break }
		val := f(vals, i)
		ret.set(i, val)
	}
	return ret
}

// nreduce reduces a function to a given list of Tensor retuning a new aggregated value
pub fn (t &Tensor[T]) nreduce[T](ts []&Tensor[T], init T, f fn (acc T, xs []T, i []int) T) !T {
	mut ret := init
	mut iters, _ := t.iterators[T](ts)!
	for {
		vals, i := iters.next() or { break }
		ret = f(ret, vals, i)
	}
	return ret
}

// with_dims returns a new Tensor adding dimensions so that it has
// at least `n` dimensions
pub fn (t &Tensor[T]) with_dims[T](n int) !&Tensor[T] {
	if t.rank() >= n {
		return t.view()
	}
	d := n - t.rank()
	mut newshape := []int{len: d, init: 1}
	newshape << t.shape
	return t.reshape(newshape)
}

// with_broadcast expands a `Tensor`s dimensions n times by broadcasting
// the shape and strides
pub fn (t &Tensor[T]) with_broadcast[T](n int) !&Tensor[T] {
	mut newshape := []int{}
	newshape << t.shape
	newshape << []int{len: n, init: 1}
	mut newstrides := []int{}
	newstrides << t.strides
	newstrides << []int{len: n}
	return t.as_strided(newshape, newstrides)
}

// diagonal returns a view of the diagonal entries
// of a two dimensional tensor
pub fn (t &Tensor[T]) diagonal[T]() &Tensor[T] {
	nel := iarray_min(t.shape)
	newshape := [nel]
	newstrides := [iarray_sum(t.strides)]
	mut ret := &Tensor[T]{
		data:    t.data
		shape:   newshape
		strides: newstrides
		size:    nel
		memory:  t.memory
	}
	ret.ensure_memory()
	return ret
}

// ravel returns a one-dimensional tensor in row-major logical order. It shares
// storage for row-major contiguous tensors and copies non-contiguous tensors.
@[inline]
pub fn (t &Tensor[T]) ravel[T]() !&Tensor[T] {
	if !t.is_row_major_contiguous() {
		return from_1d[T](t.to_array())
	}
	return t.reshape([-1])
}

// flatten returns a one-dimensional copy of a tensor in row-major logical
// order, even when the input is already contiguous.
pub fn (t &Tensor[T]) flatten[T]() !&Tensor[T] {
	return from_1d[T](t.to_array())
}

// reshape returns a Tensor with a new shape in row-major logical order.
// Row-major contiguous tensors share storage; other layouts are copied.
pub fn (t &Tensor[T]) reshape[T](shape []int) !&Tensor[T] {
	size := size_from_shape(t.shape)
	newshape, _ := shape_with_autosize(shape, size)!
	if !t.is_row_major_contiguous() {
		return from_array[T](t.to_array(), newshape)
	}
	mut ret := tensor_like_with_shape[T](t, newshape)
	ret.data = t.data
	ret.ensure_memory()
	return ret
}

// as_strided returns a view of the Tensor with new shape and strides
pub fn (t &Tensor[T]) as_strided[T](shape []int, strides []int) !&Tensor[T] {
	newshape, _ := shape_with_autosize(shape, t.size)!
	mut ret := tensor_like_with_shape_and_strides[T](t, newshape, strides)
	ret.data = t.data
	ret.ensure_memory()
	return ret
}

// transpose permutes the axes of an tensor in a specified
// order and returns a view of the data

// transpose exposes this operation as part of the public API.

// transpose exposes this operation as part of the public API.
@[direct_array_access]
pub fn (t &Tensor[T]) transpose[T](order []int) !&Tensor[T] {
	mut ret := t.view()
	n := order.len
	t.assert_rank(n)!
	mut permutation := []int{len: 32}
	mut reverse_permutation := []int{len: 32, init: -1}
	mut i := 0
	for i < n {
		mut axis := order[i]
		if axis < 0 {
			axis = t.rank() + axis
		}
		if axis < 0 || axis >= t.rank() {
			return error('Bad permutation')
		}
		if reverse_permutation[axis] != -1 {
			return error('Bad permutation')
		}
		reverse_permutation[axis] = i
		permutation[i] = axis
		i++
	}
	mut ii := 0
	for ii < n {
		ret.shape[ii] = t.shape[permutation[ii]]
		ret.strides[ii] = t.strides[permutation[ii]]
		ii++
	}
	ret.ensure_memory()
	return ret
}

// t returns a full transpose of a tensor, with the axes reversed
pub fn (t &Tensor[T]) t[T]() !&Tensor[T] {
	order := irange(0, t.rank())
	return t.transpose(order.reverse())
}

// swapaxes returns a view of an tensor with two axes swapped
pub fn (t &Tensor[T]) swapaxes[T](a1 int, a2 int) !&Tensor[T] {
	mut order := irange(0, t.rank())
	tmp := order[a1]
	order[a1] = order[a2]
	order[a2] = tmp
	return t.transpose(order)
}

// moveaxis returns a view with the axes in `source` moved to `destination`.
// Axis positions may be negative, and the remaining axes keep their order.
pub fn (t &Tensor[T]) moveaxis[T](source []int, destination []int) !&Tensor[T] {
	rank := t.rank()
	if source.len != destination.len {
		return error('moveaxis source and destination must have the same number of axes')
	}
	mut normalized_source := []int{cap: source.len}
	mut destination_order := []int{len: rank, init: -1}
	for i, source_axis in source {
		source_index := if source_axis < 0 { source_axis + rank } else { source_axis }
		destination_axis := destination[i]
		destination_index := if destination_axis < 0 {
			destination_axis + rank
		} else {
			destination_axis
		}
		if source_index < 0 || source_index >= rank {
			return error('moveaxis source axis ${source_axis} is out of range for rank ${rank}')
		}
		if destination_index < 0 || destination_index >= rank {
			return error('moveaxis destination axis ${destination_axis} is out of range for rank ${rank}')
		}
		if source_index in normalized_source {
			return error('moveaxis source axes must be unique')
		}
		if destination_order[destination_index] != -1 {
			return error('moveaxis destination axes must be unique')
		}
		normalized_source << source_index
		destination_order[destination_index] = source_index
	}

	mut remaining := []int{cap: rank - normalized_source.len}
	for axis in 0 .. rank {
		if axis !in normalized_source {
			remaining << axis
		}
	}
	mut order := []int{cap: rank}
	mut remaining_index := 0
	for axis in 0 .. rank {
		if destination_order[axis] >= 0 {
			order << destination_order[axis]
		} else {
			order << remaining[remaining_index]
			remaining_index++
		}
	}
	return t.transpose(order)
}

// rollaxis moves `axis` backwards until it lies before `start` and returns a view.
// Negative axis positions are counted from the end of the tensor.
pub fn (t &Tensor[T]) rollaxis[T](axis int, start int) !&Tensor[T] {
	rank := t.rank()
	mut normalized_axis := if axis < 0 { axis + rank } else { axis }
	mut normalized_start := if start < 0 { start + rank } else { start }
	if normalized_axis < 0 || normalized_axis >= rank {
		return error('rollaxis axis ${axis} is out of range for rank ${rank}')
	}
	if normalized_start < 0 || normalized_start > rank {
		return error('rollaxis start ${start} is out of range for rank ${rank}')
	}
	if normalized_axis < normalized_start {
		normalized_start--
	}
	return t.moveaxis([normalized_axis], [normalized_start])
}

fn fabs(x f64) f64 {
	return if x > 0.0 { x } else { -x }
}

// slice returns a tensor from a variadic list of indexing operations

// slice exposes this operation as part of the public API.

// slice exposes this operation as part of the public API.
@[direct_array_access]
pub fn (t &Tensor[T]) slice[T](idx ...[]int) !&Tensor[T] {
	mut newshape := t.shape.clone()
	mut newstrides := t.strides.clone()
	mut indexer := []int{}
	for i, dex in idx {
		mut fi := 0
		mut li := 0
		// dimension is entirely included in output
		if dex.len == 0 {
			assert newshape[i] == t.shape[i]
			assert newstrides[i] == t.strides[i]
			indexer << 0
		}
		// dimension sliced from array
		else if dex.len == 1 {
			newshape[i] = 0
			newstrides[i] = 0
			fi = dex[0]
			if fi < 0 {
				fi += t.shape[i]
			}
			indexer << fi
		}
		// dimension specified by start and stop value
		else if dex.len == 2 {
			fi = dex[0]
			li = dex[1]
			if fi < 0 {
				fi += t.shape[i]
			}
			if li < 0 {
				li += t.shape[i]
			}
			if fi == li {
				newshape[i] = 0
				newstrides[i] = 0
				indexer << fi
			} else {
				newshape[i] = li - fi
				indexer << fi
			}
		}
		// dimension specified by start, stop, and step
		else if dex.len == 3 {
			fi = dex[0]
			li = dex[1]
			step := dex[2]
			abstep := int(fabs(step))
			if fi < 0 {
				fi += t.shape[i]
			}
			if li < 0 {
				li += t.shape[i]
			}
			offset := li - fi
			newshape[i] = offset / abstep + offset % abstep
			newstrides[i] = step * newstrides[i]
			indexer << fi
		}
	}
	// remove 0 shaped dimensions
	newshape_, newstrides_ := filter_shape_not_strides(newshape, newstrides)!
	mut offset := 0
	for i in 0 .. indexer.len {
		offset += t.strides[i] * indexer[i]
	}
	mut ret := &Tensor[T]{
		shape:   newshape_.clone()
		strides: newstrides_.clone()
		size:    size_from_shape(newshape_)
		data:    t.data.offset[T](offset)
		memory:  .row_major
	}
	ret.ensure_memory()
	return ret
}

// slice_hilo returns a view of an array from a list of starting
// indices and a list of closing indices.

// slice_hilo exposes this operation as part of the public API.

// slice_hilo exposes this operation as part of the public API.
@[direct_array_access]
pub fn (t &Tensor[T]) slice_hilo[T](idx1 []int, idx2 []int) !&Tensor[T] {
	mut newshape := t.shape.clone()
	mut newstrides := t.strides.clone()
	idx_start := pad_with_zeros(idx1, t.rank())
	idx_end := pad_with_max(idx2, t.shape, t.rank())
	mut idx := []int{cap: t.rank()}
	for ii in 0 .. t.rank() {
		mut fi := idx_start[ii]
		if fi < 0 {
			fi += t.shape[ii]
		}
		mut li := idx_end[ii]
		if li < 0 {
			li += t.shape[ii]
		}
		if fi == li {
			newshape[ii] = 0
			newstrides[ii] = 0
			idx << fi
		} else {
			offset := li - fi
			newshape[ii] = offset
			idx << fi
		}
	}
	// remove 0 shaped dimensions
	newshape_, newstrides_ := filter_shape_not_strides(newshape, newstrides)!
	mut offset := 0
	for i in 0 .. t.rank() {
		offset += t.strides[i] * idx[i]
	}
	mut ret := &Tensor[T]{
		shape:   newshape_.clone()
		strides: newstrides_.clone()
		size:    size_from_shape(newshape_)
		data:    t.data.offset[T](offset)
		memory:  .row_major
	}
	ret.ensure_memory()
	return ret
}

// hamming returns the Hamming window of length `m`, matching NumPy's
// `numpy.hamming`.
pub fn hamming(m int) !&Tensor[f64] {
	return symmetric_window(m, fn (i int, n int) f64 {
		return 0.54 - 0.46 * math.cos(2.0 * math.pi * f64(i) / f64(n - 1))
	})
}

// hanning returns the Hanning (Hann) window of length `m`, matching NumPy's
// `numpy.hanning`.
pub fn hanning(m int) !&Tensor[f64] {
	return symmetric_window(m, fn (i int, n int) f64 {
		return 0.5 - 0.5 * math.cos(2.0 * math.pi * f64(i) / f64(n - 1))
	})
}

// bartlett returns the Bartlett (triangular) window of length `m`, matching
// NumPy's `numpy.bartlett`.
pub fn bartlett(m int) !&Tensor[f64] {
	return symmetric_window(m, fn (i int, n int) f64 {
		return 1.0 - math.abs(2.0 * f64(i) / f64(n - 1) - 1.0)
	})
}

// blackman returns the Blackman window of length `m`, matching NumPy's
// `numpy.blackman`.
pub fn blackman(m int) !&Tensor[f64] {
	return symmetric_window(m, fn (i int, n int) f64 {
		return 0.42 - 0.5 * math.cos(2.0 * math.pi * f64(i) / f64(n - 1)) + 0.08 * math.cos(4.0 * math.pi * f64(i) / f64(n - 1))
	})
}

fn symmetric_window(m int, generator fn (int, int) f64) !&Tensor[f64] {
	if m <= 0 {
		return from_array[f64]([]f64{}, [0])
	}
	if m == 1 {
		return from_array[f64]([1.0], [1])
	}
	mut values := []f64{len: m}
	for i in 0 .. m {
		values[i] = generator(i, m)
	}
	return from_array[f64](values, [m])
}

// kaiser returns the Kaiser window of length `m` with shape parameter `beta`,
// matching NumPy's `numpy.kaiser`.
pub fn kaiser(m int, beta f64) !&Tensor[f64] {
	if m <= 0 {
		return from_array[f64]([]f64{}, [0])
	}
	if m == 1 {
		return from_array[f64]([1.0], [1])
	}
	mut values := []f64{len: m}
	denominator := bessel_i0(beta)
	for i in 0 .. m {
		ratio := 2.0 * f64(i) / f64(m - 1) - 1.0
		values[i] = bessel_i0(beta * math.sqrt(1.0 - ratio * ratio)) / denominator
	}
	return from_array[f64](values, [m])
}

fn bessel_i0(x f64) f64 {
	mut sum := 1.0
	mut term := 1.0
	mut k := 1
	for k <= 50 {
		term *= (x / 2.0) * (x / 2.0) / f64(k * k)
		sum += term
		k++
	}
	return sum
}

// i0 computes the modified Bessel function of the first kind of order 0 for
// each element, matching NumPy's `numpy.i0`.
pub fn i0(t &Tensor[f64]) !&Tensor[f64] {
	mut result := []f64{len: t.size}
	for i in 0 .. t.size {
		result[i] = bessel_i0_value(t.get_nth(i))
	}
	return from_array[f64](result, t.shape)
}

fn bessel_i0_value(x f64) f64 {
	ax := if x < 0 { -x } else { x }
	mut sum := 1.0
	mut term := 1.0
	mut k := 1
	for k <= 100000 {
		term *= (ax / 2.0) * (ax / 2.0) / f64(k * k)
		if term != term || term == math.inf(1) || term == -math.inf(1) {
			return math.inf(1)
		}
		sum += term
		if term == 0.0 {
			break
		}
		k++
	}
	return sum
}
