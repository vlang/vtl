module vtl

import math

// The dense maximum_promoted/minimum_promoted fast path must match the
// per-element NumPy rule used by the generic path (numpy_extreme), including
// NaN propagation, signed zeros, strided/broadcast inputs, and mixed dtypes.

fn extrema_special() []f64 {
	return [1.5, -2.0, 0.0, math.nan(), math.inf(1), math.inf(-1), 3.25, -0.5, 8.0, 1e300, -1e-300,
		7.0]
}

fn extrema_special_rev() []f64 {
	return [math.nan(), -2.0, -0.0, 4.0, math.inf(1), 5.0, math.nan(), -0.5, 9.0, -1e300, -1e-300,
		7.0]
}

fn assert_bitwise_same(got &Tensor[f64], want []f64) {
	assert got.size == want.len
	for i in 0 .. want.len {
		g := got.get_nth(i)
		w := want[i]
		if math.is_nan(w) {
			assert math.is_nan(g), 'index ${i}: ${g} != NaN'
		} else {
			assert g == w && math.signbit(g) == math.signbit(w), 'index ${i}: ${g} != ${w}'
		}
	}
}

fn test_maximum_minimum_promoted_dense_matches_generic_rule() ! {
	xs := extrema_special()
	ys := extrema_special_rev()
	a := from_array[f64](xs, [3, 4])!
	b := from_array[f64](ys, [3, 4])!
	mut want_max := []f64{}
	mut want_min := []f64{}
	for i in 0 .. xs.len {
		want_max << numpy_extreme[f64](xs[i], ys[i], true, false)
		want_min << numpy_extreme[f64](xs[i], ys[i], false, false)
	}
	assert_bitwise_same(maximum_promoted[f64, f64, f64](a, b)!, want_max)
	assert_bitwise_same(minimum_promoted[f64, f64, f64](a, b)!, want_min)
}

fn test_maximum_minimum_promoted_dense_matches_strided_path() ! {
	xs := extrema_special()
	ys := extrema_special_rev()
	a := from_array[f64](xs, [3, 4])!
	b := from_array[f64](ys, [3, 4])!
	// Transposed views are not dense, so they take the generic path.
	at := a.transpose([1, 0])!
	bt := b.transpose([1, 0])!
	dense_max := maximum_promoted[f64, f64, f64](a, b)!
	dense_min := minimum_promoted[f64, f64, f64](a, b)!
	generic_max := maximum_promoted[f64, f64, f64](at, bt)!
	generic_min := minimum_promoted[f64, f64, f64](at, bt)!
	assert generic_max.shape == [4, 3]
	for row in 0 .. 3 {
		for column in 0 .. 4 {
			assert_bitwise_same(from_array[f64]([dense_max.get([row, column])], [1])!,
				[generic_max.get([column, row])])
			assert_bitwise_same(from_array[f64]([dense_min.get([row, column])], [1])!,
				[generic_min.get([column, row])])
		}
	}
}

fn test_maximum_minimum_promoted_broadcast_still_correct() ! {
	a := from_array[f64]([1.0, math.nan(), 3.0, 4.0, 5.0, 6.0], [2, 3])!
	row := from_array[f64]([2.0, 2.0, 2.0], [3])!
	one := from_array[f64]([4.5], [1])!
	assert_bitwise_same(maximum_promoted[f64, f64, f64](a, row)!, [2.0, math.nan(), 3.0, 4.0, 5.0,
		6.0])
	assert_bitwise_same(minimum_promoted[f64, f64, f64](row, a)!, [1.0, math.nan(), 2.0, 2.0, 2.0,
		2.0])
	assert_bitwise_same(maximum_promoted[f64, f64, f64](a, one)!, [4.5, math.nan(), 4.5, 4.5, 5.0,
		6.0])
}

fn test_maximum_minimum_promoted_mixed_int_float() ! {
	ints := from_array[int]([1, -5, 7, 100, 0, 3], [2, 3])!
	floats := from_array[f64]([0.5, math.nan(), 7.0, 99.5, -0.0, 3.5], [2, 3])!
	assert_bitwise_same(maximum_promoted[f64, int, f64](ints, floats)!, [1.0, math.nan(), 7.0,
		100.0, -0.0, 3.5]) // ties return the right operand
	assert_bitwise_same(minimum_promoted[f64, f64, int](floats, ints)!, [0.5, math.nan(), 7.0,
		99.5, 0.0, 3.0])
	// int32 with int64 promotes to int64; i32 with f32 promotes to f64.
	a32 := from_array[i32]([1, 9, -4, 2], [4])!
	b64 := from_array[i64]([3, 3, -7, 2], [4])!
	assert maximum_promoted[i64, i32, i64](a32, b64)!.data.data == [i64(3), 9, -4, 2]
	assert minimum_promoted[i64, i32, i64](a32, b64)!.data.data == [i64(1), 3, -7, 2]
	f32s := from_array[f32]([f32(0.5), f32(math.nan()), 2.0, 9.0], [4])!
	r := maximum_promoted[f64, i32, f32](a32, f32s)!
	assert_bitwise_same(r, [1.0, math.nan(), 2.0, 9.0])
	r2 := minimum_promoted[f64, f32, i32](f32s, a32)!
	assert_bitwise_same(r2, [0.5, math.nan(), -4.0, 2.0])
	nan_first := from_array[f32]([f32(math.nan()), 1.0], [2])!
	ones := from_array[i32]([1, 2], [2])!
	assert_bitwise_same(maximum_promoted[f64, f32, i32](nan_first, ones)!, [
		math.nan(),
		2.0,
	])
	assert_bitwise_same(minimum_promoted[f64, i32, f32](ones, nan_first)!, [
		math.nan(),
		1.0,
	])
}

fn test_maximum_minimum_promoted_empty_and_same_dtype_f32() ! {
	empty_a := from_array[f64]([]f64{}, [0])!
	assert maximum_promoted[f64, f64, f64](empty_a, empty_a)!.size == 0
	a := from_array[f32]([f32(1.0), f32(math.nan()), f32(3.0)], [3])!
	b := from_array[f32]([f32(2.0), f32(1.0), f32(math.nan())], [3])!
	r := maximum_promoted[f32, f32, f32](a, b)!
	assert r.get_nth(0) == 2.0
	assert math.is_nan(f64(r.get_nth(1)))
	assert math.is_nan(f64(r.get_nth(2)))
	m := minimum_promoted[f32, f32, f32](a, b)!
	assert m.get_nth(0) == 1.0
	assert math.is_nan(f64(m.get_nth(1)))
	assert math.is_nan(f64(m.get_nth(2)))
}
