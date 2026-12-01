module stats

import math
import vtl

// Generic reference loops (no vsl) to compare the fast paths against.
fn ref_sum_f64(values []f64) f64 {
	mut s := 0.0
	for v in values {
		s += v
	}
	return s
}

// ref_fsum is an exactly rounded-enough reference: Neumaier compensated sum.
fn ref_fsum(values []f64) f64 {
	mut s := 0.0
	mut c := 0.0
	for v in values {
		t := s + v
		if math.abs(s) >= math.abs(v) {
			c += (s - t) + v
		} else {
			c += (v - t) + s
		}
		s = t
	}
	return s + c
}

fn ref_arg(values []f64, maximum bool) int {
	mut best := 0
	if values[0] != values[0] {
		return 0
	}
	for i in 1 .. values.len {
		v := values[i]
		if v != v {
			return i
		}
		if (maximum && v > values[best]) || (!maximum && v < values[best]) {
			best = i
		}
	}
	return best
}

fn make_values(n int) []f64 {
	mut values := []f64{len: n}
	mut state := u64(88172645463325252)
	for i in 0 .. n {
		state ^= state << 13
		state ^= state >> 7
		state ^= state << 17
		values[i] = f64(i64(state % 20001) - 10000) / 7.0
	}
	return values
}

fn test_dense_f64_matches_reference_loops() ! {
	for n in [1, 5, 31, 32, 33, 100, 1000, 4097] {
		values := make_values(n)
		t := vtl.from_1d[f64](values)!
		assert min_index[f64](t) == ref_arg(values, false)
		assert max_index[f64](t) == ref_arg(values, true)
		assert min[f64](t) == values[ref_arg(values, false)]
		assert max[f64](t) == values[ref_arg(values, true)]
		mn, mx := minmax[f64](t)
		assert mn == min[f64](t)
		assert mx == max[f64](t)
		assert ptp[f64](t)! == mx - mn
		assert math.abs(sum[f64](t) - ref_fsum(values)) <= 1e-9 * math.max(1.0, math.abs(ref_fsum(values)))
		assert math.abs(mean[f64](t) - ref_fsum(values) / f64(n)) <= 1e-9
	}
}

fn test_pairwise_sum_is_at_least_as_accurate_as_sequential() ! {
	mut values := []f64{len: 200000, init: 0.1}
	values[0] = 1e8
	t := vtl.from_1d[f64](values)!
	exact := ref_fsum(values)
	err_fast := math.abs(sum[f64](t) - exact)
	err_seq := math.abs(ref_sum_f64(values) - exact)
	assert err_fast <= err_seq
	assert err_fast <= 1e-6
}

fn test_nan_position_and_all_nan() ! {
	for pos in [0, 1, 31, 32, 63, 500, 999] {
		mut values := make_values(1000)
		values[pos] = math.nan()
		t := vtl.from_1d[f64](values)!
		assert min_index[f64](t) == pos
		assert max_index[f64](t) == pos
		assert math.is_nan(min[f64](t))
		assert math.is_nan(max[f64](t))
		assert math.is_nan(ptp[f64](t)!)
		assert math.is_nan(sum[f64](t))
	}
	all_nan := vtl.from_1d[f64]([]f64{len: 100, init: math.nan()})!
	assert min_index[f64](all_nan) == 0
	assert max_index[f64](all_nan) == 0
	assert math.is_nan(ptp[f64](all_nan)!)
	mut two_nan := make_values(100)
	two_nan[40] = math.nan()
	two_nan[10] = math.nan()
	assert min_index[f64](vtl.from_1d[f64](two_nan)!) == 10
}

fn test_ties_infinities_and_signed_zero() ! {
	mut ties := []f64{len: 100, init: 1.0}
	ties[20] = 5.0
	ties[70] = 5.0
	ties[30] = -5.0
	ties[90] = -5.0
	t := vtl.from_1d[f64](ties)!
	assert max_index[f64](t) == 20
	assert min_index[f64](t) == 30

	mut inf := make_values(100)
	inf[50] = math.inf(1)
	inf[60] = math.inf(-1)
	it := vtl.from_1d[f64](inf)!
	assert max[f64](it) == math.inf(1)
	assert min[f64](it) == math.inf(-1)
	assert math.is_inf(ptp[f64](it)!, 1)
	assert max_index[f64](it) == 50
	assert min_index[f64](it) == 60

	// +0 / -0 compare equal: VTL keeps the first occurrence, as before.
	mut zeros := []f64{len: 64, init: 3.0}
	zeros[10] = 0.0
	zeros[40] = -0.0
	zt := vtl.from_1d[f64](zeros)!
	assert min_index[f64](zt) == 10
	assert !math.signbit(min[f64](zt))
	mut zeros2 := []f64{len: 64, init: -3.0}
	zeros2[10] = -0.0
	zeros2[40] = 0.0
	zt2 := vtl.from_1d[f64](zeros2)!
	assert max_index[f64](zt2) == 10
	assert math.signbit(max[f64](zt2))
}

fn test_f32_dense_and_nan() ! {
	mut values := []f32{len: 500}
	for i in 0 .. 500 {
		values[i] = f32((i * 37) % 211) - 100
	}
	t := vtl.from_1d[f32](values)!
	mut best_min := 0
	mut best_max := 0
	for i in 1 .. 500 {
		if values[i] < values[best_min] {
			best_min = i
		}
		if values[i] > values[best_max] {
			best_max = i
		}
	}
	assert min_index[f32](t) == best_min
	assert max_index[f32](t) == best_max
	assert ptp[f32](t)! == values[best_max] - values[best_min]
	mut total := f32(0)
	for v in values {
		total += v
	}
	assert math.abs(f64(sum[f32](t)) - f64(total)) < 1e-2
	values[77] = f32(math.nan())
	tn := vtl.from_1d[f32](values)!
	assert min_index[f32](tn) == 77
	assert math.is_nan(f64(ptp[f32](tn)!))
}

fn test_strided_views_and_int_dtypes_unchanged() ! {
	values := make_values(40 * 50)
	m := vtl.from_array[f64](values, [40, 50])!
	tr := m.transpose([1, 0])!
	flat := tr.copy(.row_major)
	assert min_index[f64](tr) == min_index[f64](flat)
	assert max_index[f64](tr) == max_index[f64](flat)
	assert min[f64](tr) == min[f64](flat)
	assert ptp[f64](tr)! == ptp[f64](flat)!
	assert math.abs(sum[f64](tr) - sum[f64](flat)) < 1e-6

	mut ints := []int{len: 300}
	for i in 0 .. 300 {
		ints[i] = (i * 7919) % 1013 - 500
	}
	it := vtl.from_1d[int](ints)!
	mut s := 0
	for v in ints {
		s += v
	}
	assert sum[int](it) == s
	mut lo := 0
	mut hi := 0
	for i in 1 .. 300 {
		if ints[i] < ints[lo] {
			lo = i
		}
		if ints[i] > ints[hi] {
			hi = i
		}
	}
	assert min_index[int](it) == lo
	assert max_index[int](it) == hi
	assert ptp[int](it)! == ints[hi] - ints[lo]
}

fn test_empty_and_axis_paths() ! {
	empty := vtl.from_1d[f64]([]f64{})!
	assert sum[f64](empty) == 0.0
	assert mean[f64](empty) == 0.0
	assert min[f64](empty) == 0.0
	if _ := ptp[f64](empty) {
		assert false
	}
	values := make_values(6 * 64)
	m := vtl.from_array[f64](values, [6, 64])!
	pt := ptp_along_axis[f64](m, 1, false)!
	for r in 0 .. 6 {
		row := values[r * 64..(r + 1) * 64]
		mut lo := row[0]
		mut hi := row[0]
		for v in row {
			lo = math.min(lo, v)
			hi = math.max(hi, v)
		}
		assert pt.get([r]) == hi - lo
	}
}
