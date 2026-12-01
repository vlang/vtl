module vtl

import math

// The contiguous fast paths must agree with the generic iterator-based path
// (Tensor.map / nmap) element for element, including NaN and Inf.

fn same_f64(a f64, b f64) bool {
	if math.is_nan(a) || math.is_nan(b) {
		return math.is_nan(a) && math.is_nan(b)
	}
	return a == b
}

fn assert_same_values(got &Tensor[f64], want &Tensor[f64]) {
	assert got.shape == want.shape
	for i in 0 .. got.size {
		assert same_f64(got.get_nth(i), want.get_nth(i)), 'index ${i}: ${got.get_nth(i)} != ${want.get_nth(i)}'
	}
}

fn special_values() []f64 {
	return [1.5, -2.0, 0.0, math.nan(), math.inf(1), math.inf(-1), 3.25, -0.5, 8.0, 1e300, -1e-300,
		7.0]
}

fn test_scalar_ops_match_generic_contiguous_nan_inf() ! {
	t := from_array[f64](special_values(), [3, 4])!
	s := 2.5
	assert_same_values(t.add_scalar(s)!, t.map(fn [s] (x f64, _ []int) f64 {
		return x + s
	}))
	assert_same_values(t.subtract_scalar(s)!, t.map(fn [s] (x f64, _ []int) f64 {
		return x - s
	}))
	assert_same_values(t.multiply_scalar(s)!, t.map(fn [s] (x f64, _ []int) f64 {
		return x * s
	}))
	assert_same_values(t.divide_scalar(s)!, t.map(fn [s] (x f64, _ []int) f64 {
		return x / s
	}))
	zero := 0.0
	assert_same_values(t.divide_scalar(zero)!, t.map(fn [zero] (x f64, _ []int) f64 {
		return x / zero
	}))
}

fn test_scalar_ops_strided_view_matches_generic() ! {
	t := from_array[f64](special_values(), [3, 4])!
	v := t.transpose([1, 0])!
	assert !v.is_row_major_contiguous()
	s := -1.25
	assert_same_values(v.add_scalar(s)!, v.map(fn [s] (x f64, _ []int) f64 {
		return x + s
	}))
	assert_same_values(v.multiply_scalar(s)!, v.map(fn [s] (x f64, _ []int) f64 {
		return x * s
	}))
	assert_same_values(v.subtract_scalar(s)!, v.map(fn [s] (x f64, _ []int) f64 {
		return x - s
	}))
	assert_same_values(v.divide_scalar(s)!, v.map(fn [s] (x f64, _ []int) f64 {
		return x / s
	}))
}

fn test_scalar_ops_integers_and_f32() ! {
	ti := from_array[i32]([i32(1), -2, 3, 0, 5, -6], [2, 3])!
	r := ti.add_scalar(i32(4))!
	assert r.data.data == [i32(5), 2, 7, 4, 9, -2]
	assert ti.subtract_scalar(i32(1))!.data.data == [i32(0), -3, 2, -1, 4, -7]
	assert ti.multiply_scalar(i32(-2))!.data.data == [i32(-2), 4, -6, 0, -10, 12]
	assert ti.divide_scalar(i32(2))!.data.data == [i32(0), -1, 1, 0, 2, -3]
	tu := from_array[u8]([u8(1), 2, 250], [3])!
	assert tu.add_scalar(u8(10))!.data.data == [u8(11), 12, 4]
	tf := from_array[f32]([f32(1.5), -2.5, 4.0], [3])!
	assert tf.multiply_scalar(f32(2.0))!.data.data == [f32(3.0), -5.0, 8.0]
}

fn test_scalar_ops_empty_tensor() ! {
	t := from_array[f64]([]f64{}, [0])!
	assert t.add_scalar(1.0)!.size == 0
	assert t.divide_scalar(2.0)!.size == 0
	assert t.abs().size == 0
}

fn test_scalar_ops_preserve_string_and_bool_paths() ! {
	tb := from_array[bool]([true, false], [2])!
	rb := tb.add_scalar(false)!
	assert rb.data.data[0] && !rb.data.data[1]
	ts := from_array[string](['a', 'b'], [2])!
	rs := ts.add_scalar('x')!
	assert rs.data.data[0] == 'ax' && rs.data.data[1] == 'bx'
}

fn test_abs_fast_path_matches_generic() ! {
	t := from_array[f64](special_values(), [3, 4])!
	want := t.map(fn (x f64, _ []int) f64 {
		return math.abs(x)
	})
	assert_same_values(t.abs(), want)
	v := t.transpose([1, 0])!
	assert_same_values(v.abs(), v.map(fn (x f64, _ []int) f64 {
		return math.abs(x)
	}))
	neg_zero := from_array[f64]([-0.0, 0.0], [2])!
	assert !math.signbit(neg_zero.abs().get_nth(0))
	ti := from_array[i64]([i64(-3), 4, 0], [3])!
	assert ti.abs().data.data == [i64(3), 4, 0]
	tu := from_array[u32]([u32(3), 4], [2])!
	assert tu.abs().data.data == [u32(3), 4]
}

fn test_unary_promoted_fast_path_matches_generic() ! {
	t := from_array[f64]([0.0, 0.5, -1.0, math.nan(), math.inf(1), 2.0, 3.0, 100.0], [
		2,
		4,
	])!
	assert_same_values(tanh_promoted[f64, f64](t)!, t.map(fn (x f64, _ []int) f64 {
		return math.tanh(x)
	}))
	assert_same_values(exp_promoted[f64, f64](t)!, t.map(fn (x f64, _ []int) f64 {
		return math.exp(x)
	}))
	assert_same_values(sqrt_promoted[f64, f64](t)!, t.map(fn (x f64, _ []int) f64 {
		return math.sqrt(x)
	}))
	v := t.transpose([1, 0])!
	assert_same_values(log_promoted[f64, f64](v)!, v.map(fn (x f64, _ []int) f64 {
		return math.log(x)
	}))
	// Integer input promotes to f64; i8 promotes to f32.
	ti := from_array[i32]([i32(1), 4, 9], [3])!
	r := sqrt_promoted[f64, i32](ti)!
	assert r.data.data == [1.0, 2.0, 3.0]
	t8 := from_array[i8]([i8(1), 4], [2])!
	r8 := sqrt_promoted[f32, i8](t8)!
	assert r8.data.data == [f32(1.0), 2.0]
	e := from_array[f64]([]f64{}, [0])!
	assert tanh_promoted[f64, f64](e)!.size == 0
}

fn test_scalar_promoted_fast_path_matches_generic() ! {
	t := from_array[f64](special_values(), [3, 4])!
	s := 2.0
	assert_same_values(add_scalar_promoted[f64, f64, f64](t, s)!, t.add_scalar(s)!)
	assert_same_values(subtract_scalar_promoted[f64, f64, f64](t, s)!, t.subtract_scalar(s)!)
	assert_same_values(multiply_scalar_promoted[f64, f64, f64](t, s)!, t.multiply_scalar(s)!)
	assert_same_values(divide_scalar_promoted[f64, f64, f64](t, s)!, t.divide_scalar(s)!)
	// Scalar on the left keeps operand order.
	left := scalar_left_promoted[f64, f64, f64](s, t, .subtract)!
	assert_same_values(left, t.map(fn [s] (x f64, _ []int) f64 {
		return s - x
	}))
	leftdiv := scalar_left_promoted[f64, f64, f64](s, t, .divide)!
	assert_same_values(leftdiv, t.map(fn [s] (x f64, _ []int) f64 {
		return s / x
	}))
	// Strided view.
	v := t.transpose([1, 0])!
	assert_same_values(add_scalar_promoted[f64, f64, f64](v, s)!, v.map(fn [s] (x f64, _ []int) f64 {
		return x + s
	}))
	// Mixed integer / float promotion.
	ti := from_array[i32]([i32(1), 2, 3, 4], [4])!
	r := multiply_scalar_promoted[f64, i32, f64](ti, 0.5)!
	assert r.data.data == [0.5, 1.0, 1.5, 2.0]
	rd := divide_scalar_promoted[f64, i32, i32](ti, i32(2))!
	assert rd.data.data == [0.5, 1.0, 1.5, 2.0]
	e := from_array[f64]([]f64{}, [0])!
	assert add_scalar_promoted[f64, f64, f64](e, 1.0)!.size == 0
}

fn test_binary_promoted_fast_path_broadcast_and_dense() ! {
	a := from_array[f64]([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])!
	b := from_array[f64]([10.0, 20.0, 30.0, 40.0, 50.0, 60.0], [2, 3])!
	row := from_array[f64]([1.0, 2.0, 3.0], [3])!
	one := from_array[f64]([2.0], [1])!
	assert add_promoted[f64, f64, f64](a, b)!.data.data == [11.0, 22.0, 33.0, 44.0, 55.0, 66.0]
	assert subtract_promoted[f64, f64, f64](a, one)!.data.data == [-1.0, 0.0, 1.0, 2.0, 3.0, 4.0]
	assert subtract_promoted[f64, f64, f64](one, a)!.data.data == [1.0, 0.0, -1.0, -2.0, -3.0,
		-4.0]
	assert divide_promoted[f64, f64, f64](b, one)!.data.data == [5.0, 10.0, 15.0, 20.0, 25.0, 30.0]
	assert multiply_promoted[f64, f64, f64](a, row)!.data.data == [1.0, 4.0, 9.0, 4.0, 10.0, 18.0]
	at := a.transpose([1, 0])!
	bt := b.transpose([1, 0])!
	r := add_promoted[f64, f64, f64](at, bt)!
	assert r.shape == [3, 2]
	assert r.get([2, 1]) == 66.0
	assert r.get([0, 1]) == 44.0
}

fn test_extrema_fast_path_nan_inf_and_ties() ! {
	av := [1.0, math.nan(), 3.0, math.inf(1), -0.0, 5.0, math.nan(), math.inf(-1)]
	bv := [2.0, 2.0, math.nan(), math.inf(-1), 0.0, 5.0, math.nan(), math.inf(-1)]
	a := from_array[f64](av, [8])!
	b := from_array[f64](bv, [8])!
	mx := a.max(b)!
	mn := a.min(b)!
	for i in 0 .. 8 {
		want_max := numpy_extreme[f64](av[i], bv[i], true, false)
		want_min := numpy_extreme[f64](av[i], bv[i], false, false)
		assert same_f64(mx.get_nth(i), want_max), 'max ${i}'
		assert same_f64(mn.get_nth(i), want_min), 'min ${i}'
	}
	// Strided and broadcast inputs use the generic path and must agree.
	m2 := from_array[f64](av, [2, 4])!
	m3 := from_array[f64](bv, [2, 4])!
	t2 := m2.transpose([1, 0])!
	t3 := m3.transpose([1, 0])!
	mt := t2.max(t3)!
	for i in 0 .. 4 {
		for j in 0 .. 2 {
			assert same_f64(mt.get([i, j]), numpy_extreme[f64](t2.get([i, j]), t3.get([
				i,
				j,
			]),
				true, false))
		}
	}
	f32a := from_array[f32]([f32(1), f32(math.nan()), 3], [3])!
	f32b := from_array[f32]([f32(2), 2, f32(math.nan())], [3])!
	r32 := f32a.max(f32b)!
	assert r32.get_nth(0) == f32(2)
	assert math.is_nan(f64(r32.get_nth(1)))
	assert math.is_nan(f64(r32.get_nth(2)))
	ai := from_array[i32]([i32(1), 5, 3], [3])!
	bi := from_array[i32]([i32(2), 4, 3], [3])!
	assert ai.max(bi)!.data.data == [i32(2), 5, 3]
	assert ai.min(bi)!.data.data == [i32(1), 4, 3]
	e := from_array[f64]([]f64{}, [0])!
	assert e.max(e)!.size == 0
}
