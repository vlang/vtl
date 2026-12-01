module core

import math
import vtl

// Dense f64/f32 exp, expm1, log, log1p, tanh and sigmoid route through the vsl
// vectorized array kernels. They are accurate to <= ~1.4 ulp against math.* and
// share its special-value behaviour; strided, empty and other-dtype inputs keep
// the generic path.

// The kernels are <= ~1.4 ulp from the true value; V's own math.expm1 is a few
// ulp off at some arguments (e.g. -0.5), so the reference bound is looser.
const max_ulp = 4.0

fn ulp_distance_f64(got f64, want f64) f64 {
	if math.is_nan(want) {
		return if math.is_nan(got) { 0.0 } else { 1e300 }
	}
	if math.is_inf(want, 0) || got == want {
		return if got == want { 0.0 } else { 1e300 }
	}
	if math.is_nan(got) || math.is_inf(got, 0) {
		return 1e300
	}
	u := math.abs(math.nextafter(want, math.inf(1)) - want)
	return math.abs(got - want) / u
}

fn ulp_distance_f32(got f32, want f32) f64 {
	if math.is_nan(f64(want)) {
		return if math.is_nan(f64(got)) { 0.0 } else { 1e300 }
	}
	if got == want {
		return 0.0
	}
	if math.is_inf(f64(want), 0) || math.is_nan(f64(got)) || math.is_inf(f64(got), 0) {
		return 1e300
	}
	next := math.nextafter32(want, f32(math.inf(1)))
	return math.abs(f64(got) - f64(want)) / math.abs(f64(next) - f64(want))
}

fn special_inputs_f64() []f64 {
	mut v := [0.0, math.copysign(0.0, -1.0), 1.0, -1.0, 0.5, -0.5, 1e-300, 5e-324, -5e-324,
		2.2250738585072014e-308, 1e-10, -1e-10, 20.0, -20.0, 40.0, 700.0, -700.0, 709.7, 710.0,
		-745.0, -746.0, 1e300, math.inf(1), math.inf(-1), math.nan(), 2.718281828459045, 10.0,
		100.0]
	for i in 0 .. 257 {
		v << f64(i - 128) / 8.0
		v << f64(i + 1) * 1.37e-3
	}
	return v
}

fn check_f64(name string, got &vtl.Tensor[f64], xs []f64, want fn (f64) f64) {
	for i, x in xs {
		d := ulp_distance_f64(got.get_nth(i), want(x))
		assert d <= max_ulp, '${name}(${x}) = ${got.get_nth(i)}, want ${want(x)} (${d} ulp)'
	}
}

fn check_f32(name string, got &vtl.Tensor[f32], xs []f32, want fn (f64) f64) {
	for i, x in xs {
		w := f32(want(f64(x)))
		d := ulp_distance_f32(got.get_nth(i), w)
		assert d <= max_ulp, '${name}(${x}) = ${got.get_nth(i)}, want ${w} (${d} ulp)'
	}
}

fn sigmoid_ref(x f64) f64 {
	return 1.0 / (1.0 + math.exp(-x))
}

fn test_vmath_f64_matches_libm_within_ulp() ! {
	xs := special_inputs_f64()
	t := vtl.from_array(xs, [xs.len])!
	check_f64('exp', t.exp(), xs, math.exp)
	check_f64('expm1', t.expm1(), xs, math.expm1)
	check_f64('log', t.log(), xs, math.log)
	check_f64('log1p', t.log1p(), xs, math.log1p)
	check_f64('tanh', t.tanh(), xs, math.tanh)
	check_f64('sigmoid', t.sigmoid(), xs, sigmoid_ref)
}

fn test_vmath_f64_special_values_identical() ! {
	t := vtl.from_array([0.0, math.copysign(0.0, -1.0), math.inf(1), math.inf(-1), math.nan(),
		-1.0],
		[6])!
	e := t.exp()
	assert e.get_nth(0) == 1.0 && e.get_nth(2) == math.inf(1) && e.get_nth(3) == 0.0
	assert math.is_nan(e.get_nth(4))
	l := t.log()
	assert l.get_nth(0) == math.inf(-1) && l.get_nth(1) == math.inf(-1)
	assert math.is_nan(l.get_nth(5)) && l.get_nth(2) == math.inf(1)
	th := t.tanh()
	assert th.get_nth(2) == 1.0 && th.get_nth(3) == -1.0
	assert math.signbit(th.get_nth(1)) && th.get_nth(1) == 0.0
	em := t.expm1()
	assert em.get_nth(3) == -1.0 && math.signbit(em.get_nth(1))
	lp := t.log1p()
	assert lp.get_nth(5) == math.inf(-1) && math.signbit(lp.get_nth(1))
}

fn test_vmath_f32_matches_f64_reference_within_ulp() ! {
	mut xs := []f32{}
	for x in special_inputs_f64() {
		if math.is_nan(x) || math.abs(x) < 1e-30 && x != 0.0 {
			continue
		}
		if math.abs(x) < 1e30 || math.is_inf(x, 0) {
			xs << f32(x)
		}
	}
	t := vtl.from_array(xs, [xs.len])!
	check_f32('exp', t.exp(), xs, math.exp)
	check_f32('expm1', t.expm1(), xs, math.expm1)
	check_f32('log', t.log(), xs, math.log)
	check_f32('log1p', t.log1p(), xs, math.log1p)
	check_f32('tanh', t.tanh(), xs, math.tanh)
	check_f32('sigmoid', t.sigmoid(), xs, sigmoid_ref)
}

fn test_vmath_strided_uses_generic_path_exactly() ! {
	base := vtl.from_array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0], [2, 3])!
	tr := base.transpose([1, 0])!
	e := tr.exp()
	s := tr.sigmoid()
	for i in 0 .. 3 {
		for j in 0 .. 2 {
			assert e.get([i, j]) == math.exp(base.get([j, i]))
			assert s.get([i, j]) == sigmoid_ref(base.get([j, i]))
		}
	}
}

fn test_vmath_empty_and_single() ! {
	empty := vtl.from_array([]f64{}, [0])!
	assert empty.exp().size == 0
	assert empty.sigmoid().size == 0
	one := vtl.from_array([1.0], [1])!
	assert ulp_distance_f64(one.tanh().get_nth(0), math.tanh(1.0)) <= max_ulp
}

fn test_vmath_promoted_matches_within_ulp() ! {
	xs := special_inputs_f64()
	t := vtl.from_array(xs, [xs.len])!
	check_f64('exp_promoted', vtl.exp_promoted[f64, f64](t)!, xs, math.exp)
	check_f64('expm1_promoted', vtl.expm1_promoted[f64, f64](t)!, xs, math.expm1)
	check_f64('log_promoted', vtl.log_promoted[f64, f64](t)!, xs, math.log)
	check_f64('log1p_promoted', vtl.log1p_promoted[f64, f64](t)!, xs, math.log1p)
	check_f64('tanh_promoted', vtl.tanh_promoted[f64, f64](t)!, xs, math.tanh)
	// Promotion from f32 to f64 and integer inputs keep the generic path.
	ti := vtl.from_array([0, 1, 2, 3], [4])!
	r := vtl.exp_promoted[f64, int](ti)!
	for i in 0 .. 4 {
		assert r.get_nth(i) == math.exp(f64(i))
	}
	tf := vtl.from_array([f32(0.5), f32(1.5)], [2])!
	r32 := vtl.exp_promoted[f32, f32](tf)!
	assert ulp_distance_f32(r32.get_nth(0), f32(math.exp(0.5))) <= max_ulp
}
