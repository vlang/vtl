module core

import vtl
import math
import math.complex as vcomplex

fn test_abs() {
	a := vtl.from_1d([-1, 2, -3, 4])!
	result := a.abs()
	expected := vtl.from_1d([1, 2, 3, 4])!
	assert result.array_equal(expected)
}

fn test_abs_preserves_large_integer_precision() {
	values := vtl.from_1d[i64]([-9_007_199_254_740_993, 9_007_199_254_740_993])!
	assert values.abs().to_array() == [9_007_199_254_740_993, 9_007_199_254_740_993]

	unsigned := vtl.from_1d[u64]([9_007_199_254_740_993])!
	assert unsigned.abs().to_array() == [9_007_199_254_740_993]
}

fn test_abs_preserves_signed_minimum() {
	minimum := i64(-9_223_372_036_854_775_807) - 1
	minimum_i32 := i32(-2_147_483_647) - 1
	minimum_i16 := i16(-32_767) - 1
	assert vtl.from_1d[i64]([minimum])!.abs().to_array() == [minimum]
	assert vtl.from_1d[i32]([minimum_i32])!.abs().to_array() == [minimum_i32]
	assert vtl.from_1d[i16]([minimum_i16])!.abs().to_array() == [minimum_i16]
	assert vtl.from_1d[i8]([-128])!.abs().to_array() == [-128]
	assert vtl.from_1d[int]([min_int])!.abs().to_array() == [min_int]
	assert vtl.from_1d[u32]([4_000_000_000])!.abs().to_array() == [4_000_000_000]
	assert vtl.from_1d[u16]([65_535])!.abs().to_array() == [65_535]
	assert vtl.from_1d[u8]([255])!.abs().to_array() == [255]
}

fn test_abs_preserves_float_ieee_behavior() {
	values := vtl.from_1d[f64]([-0.0, math.nan(), -2.5])!
	result := values.abs()
	assert !math.signbit(result.get_nth(0))
	assert math.is_nan(result.get_nth(1))
	assert result.get_nth(2) == 2.5
	assert vtl.from_1d[f32]([-2.5])!.abs().get_nth(0) == f32(2.5)
}

fn test_abs_preserves_scalar_empty_and_strided_shapes() {
	scalar := vtl.from_array[f64]([-4.5], [])!
	scalar_abs := scalar.abs()
	assert scalar_abs.shape == []
	assert scalar_abs.get_nth(0) == 4.5

	empty := vtl.empty[f64]([0])
	assert empty.abs().shape == [0]

	base := vtl.from_2d([[-1.0, -2.0], [-3.0, -4.0]])!
	view := base.transpose([1, 0])!
	assert view.abs().to_array() == [1.0, 3.0, 2.0, 4.0]
}

fn test_sign_and_heaviside() {
	values := vtl.from_1d([-2.0, -0.0, 0.0, 3.0])!
	assert values.sign().array_equal(vtl.from_1d([-1.0, 0.0, 0.0, 1.0])!)
	assert values.heaviside(0.25).array_equal(vtl.from_1d([0.0, 0.25, 0.25, 1.0])!)
	assert vtl.from_1d([-2, 0, 4])!.sign().array_equal(vtl.from_1d([-1, 0, 1])!)
}

fn test_sign_and_heaviside_preserve_nan() {
	nan := math.nan()
	values := vtl.from_1d([-1.0, nan, 1.0])!
	signs := values.sign()
	heavisides := values.heaviside(0.5)
	assert signs.get_nth(0) == -1.0
	assert math.is_nan(signs.get_nth(1))
	assert signs.get_nth(2) == 1.0
	assert heavisides.get_nth(0) == 0.0
	assert math.is_nan(heavisides.get_nth(1))
	assert heavisides.get_nth(2) == 1.0
}

fn test_sign_matches_numpy_real_special_values_and_signed_zero() {
	values := vtl.from_1d([math.inf(-1), -0.0, 0.0, math.inf(1), math.nan()])!
	signs := values.sign()
	assert signs.get_nth(0) == -1.0
	assert signs.get_nth(1) == 0.0 && !math.signbit(signs.get_nth(1))
	assert signs.get_nth(2) == 0.0 && !math.signbit(signs.get_nth(2))
	assert signs.get_nth(3) == 1.0
	assert math.is_nan(signs.get_nth(4))

	float32_values := vtl.from_1d[f32]([f32(math.inf(-1)), f32(-0.0), f32(math.inf(1))])!
	float32_signs := float32_values.sign()
	assert float32_signs.to_array() == [f32(-1.0), f32(0.0), f32(1.0)]
	assert !math.signbit(float32_signs.get_nth(1))
}

fn test_complex_sign_matches_numpy_phase_and_special_values() ! {
	input := vtl.from_1d[vcomplex.Complex]([
		vcomplex.Complex{ re: 3, im: 4 },
		vcomplex.Complex{ re: -3, im: 4 },
		vcomplex.Complex{},
		vcomplex.Complex{ re: math.inf(1), im: -1 },
		vcomplex.Complex{ re: 1, im: math.inf(-1) },
		vcomplex.Complex{ re: math.inf(-1), im: math.inf(1) },
		vcomplex.Complex{ re: math.nan(), im: 2 },
		vcomplex.Complex{ re: 1, im: math.nan() },
		vcomplex.Complex{ re: -0.0, im: 0.0 },
	])!
	signs := input.sign()
	assert signs.get_nth(0) == vcomplex.Complex{ re: 0.6, im: 0.8 }
	assert signs.get_nth(1) == vcomplex.Complex{ re: -0.6, im: 0.8 }
	assert signs.get_nth(2) == vcomplex.Complex{}
	assert signs.get_nth(3) == vcomplex.Complex{ re: 1 }
	assert signs.get_nth(4) == vcomplex.Complex{ im: -1 }
	assert math.is_nan(signs.get_nth(5).re) && math.is_nan(signs.get_nth(5).im)
	assert math.is_nan(signs.get_nth(6).re) && math.is_nan(signs.get_nth(6).im)
	assert math.is_nan(signs.get_nth(7).re) && math.is_nan(signs.get_nth(7).im)
	assert signs.get_nth(8) == vcomplex.Complex{}
	assert vtl.empty[vcomplex.Complex]([0]).sign().shape == [0]
}

fn test_clip_limits_values_and_preserves_type() {
	ints := vtl.from_1d([-4, 2, 9])!
	assert ints.clip(-1, 5)!.array_equal[int](vtl.from_1d([-1, 2, 5])!)
	floats := vtl.from_1d([-4.0, 2.5, 9.0])!
	assert floats.clip(-1.0, 5.0)!.array_equal(vtl.from_1d([-1.0, 2.5, 5.0])!)
}

fn test_clip_preserves_nan_and_rejects_invalid_bounds() {
	values := vtl.from_1d([math.nan(), 1.0])!
	clipped := values.clip(0.0, 2.0)!
	assert math.is_nan(clipped.get_nth(0))
	assert clipped.get_nth(1) == 1.0
	expect_clip_error(values, 2.0, 1.0)
	expect_clip_error(values, math.nan(), 1.0)
}

fn expect_clip_error(values &vtl.Tensor[f64], min_value f64, max_value f64) {
	values.clip(min_value, max_value) or { return }
	panic('expected invalid clip bounds to return an error')
}

fn test_clip_tensor_broadcasts_bounds_in_one_result() {
	values := vtl.from_array([1, 2, 3, 4, 5, 6], [2, 3])!
	lower := vtl.from_1d([2, 2, 2])!
	upper := vtl.from_array([3, 5], [2, 1])!
	got := vtl.clip_tensor(values, lower, upper)!
	expected := vtl.from_array([2, 2, 3, 4, 5, 5], [2, 3])!
	assert got.array_equal(expected)
}

fn test_clip_tensor_handles_float_nans_and_invalid_bounds() {
	values := vtl.from_1d([math.nan(), -2.0, 3.0])!
	lower := vtl.from_1d([0.0])!
	upper := vtl.from_1d([1.0])!
	got := vtl.clip_tensor(values, lower, upper)!
	assert math.is_nan(got.get_nth(0))
	assert got.to_array()[1..] == [0.0, 1.0]
	bad_lower := vtl.from_1d([2.0])!
	if _ := vtl.clip_tensor(values, bad_lower, upper) {
		assert false, 'clip_tensor must reject reversed bounds'
	}
}

fn test_clip_tensor_reads_reversed_tensor_views_by_stride() {
	values := vtl.from_1d([1, 2, 3])!.flip()!
	lower := vtl.from_1d([0])!
	upper := vtl.from_1d([2])!
	got := vtl.clip_tensor(values, lower, upper)!
	assert got.to_array() == [2, 2, 1]
}

fn test_isclose_numpy_rule_and_broadcast() {
	a := vtl.from_array([100.0, 1.0, 3.0, 4.0], [2, 2])!
	b := vtl.from_1d([100.0005, 2.0])!
	got := a.isclose(b, rtol: 1e-5, atol: 1e-8)!
	expected := vtl.from_array([true, false, false, false], [2, 2])!
	assert got.array_equal(expected)
	assert !a.allclose(b, rtol: 1e-5, atol: 1e-8)!
	assert a.allclose(a)!
}

fn test_isclose_nan_infinity_and_large_finite_values() {
	nan := math.nan()
	inf := math.inf(1)
	left := vtl.from_1d([nan, nan, inf, inf, 1.7e308, -1.7e308])!
	right := vtl.from_1d([nan, 1.0, inf, -inf, -1.7e308, 1.7e308])!
	got := left.isclose(right, rtol: 1.0, atol: 0.0, equal_nan: true)!
	expected := vtl.from_1d([true, false, true, false, false, false])!
	assert got.array_equal(expected)
}

fn test_is_nan_matches_numpy_for_float_views_and_integer_tensors() {
	nan := math.nan()
	values := vtl.from_array([nan, 1.0, math.inf(1), -2.0], [2, 2])!.flip(1)!
	expected := vtl.from_array([false, true, false, false], [2, 2])!
	assert values.is_nan().array_equal(expected)
	assert vtl.from_1d([1, -2, 0])!.is_nan().array_equal(vtl.from_1d([false, false, false])!)
}

fn test_is_inf_and_is_finite_match_numpy_for_float_views_and_integers() {
	values := vtl.from_1d([math.inf(1), math.nan(), -math.inf(1), 2.0])!.flip()!
	assert values.is_inf(0).to_array() == [false, true, false, true]
	assert values.is_inf(1).to_array() == [false, false, false, true]
	assert values.is_inf(-1).to_array() == [false, true, false, false]
	assert values.is_finite().to_array() == [true, false, false, false]
	assert vtl.from_1d([1, -2, 0])!.is_finite().to_array() == [true, true, true]
}

fn test_allclose_broadcasts_without_changing_isclose_semantics() {
	a := vtl.from_array([1.0, 2.0, 3.0, 4.0], [2, 2])!
	b := vtl.from_1d([1.0, 2.0])!
	assert !a.allclose(b)!
	assert a.allclose(a)!
	repeated_rows := vtl.from_array([1.0, 2.0, 1.0, 2.0], [2, 2])!
	assert repeated_rows.allclose(b)!
	transposed := a.t()!
	transposed_expected := vtl.from_array([1.0, 3.0, 2.0, 4.0], [2, 2])!
	assert transposed.allclose(transposed_expected)!
	assert transposed.isclose(transposed_expected, rtol: 0.0, atol: 0.0)!.all()
}

fn test_isclose_rejects_invalid_tolerances() {
	a := vtl.from_1d([1.0])!
	expect_isclose_error(a, -1.0, 0.0)
	expect_isclose_error(a, 0.0, math.inf(1))
	expect_allclose_error(a, -1.0, 0.0)
	expect_allclose_error(a, 0.0, math.inf(1))
}

fn expect_isclose_error(a &vtl.Tensor[f64], rtol f64, atol f64) {
	a.isclose(a, rtol: rtol, atol: atol) or { return }
	panic('expected invalid tolerance to return an error')
}

fn expect_allclose_error(a &vtl.Tensor[f64], rtol f64, atol f64) {
	a.allclose(a, rtol: rtol, atol: atol) or { return }
	panic('expected invalid tolerance to return an error')
}

fn test_acos() {
	a := vtl.from_1d([-1.0, 0, 1])!
	result := a.acos()
	expected := vtl.from_1d([3.141592653589793, 1.5707963267948966, 0])!
	assert result.array_equal(expected)
}

fn test_acosh() {
	a := vtl.from_1d([1.0, 2, 3])!
	result := a.acosh()
	expected := vtl.from_1d([0.0, 1.3169578969248166, 1.7627471740390859])!
	assert result.allclose(expected)!
}

fn test_asin() {
	a := vtl.from_1d([-1.0, 0, 1])!
	result := a.asin()
	expected := vtl.from_1d([-1.5707963267948966, 0.0, 1.5707963267948966])!
	assert result.array_equal(expected)
}

fn test_asinh() {
	a := vtl.from_1d([-1.0, 0, 1])!
	result := a.asinh()
	expected := vtl.from_1d([-0.881373587019543, 0.0, 0.881373587019543])!
	assert result.allclose(expected)!
}

fn test_atan() {
	a := vtl.from_1d([-1.0, 0, 1])!
	result := a.atan()
	expected := vtl.from_1d([-0.7853981633974483, 0.0, 0.7853981633974483])!
	assert result.array_equal(expected)
}

fn test_atan2() {
	a := vtl.from_1d([1.0, 2, 3])!
	b := vtl.from_1d([4.0, 5, 6])!
	result := a.atan2(b)!
	expected := vtl.from_1d([0.24497866312686414, 0.3805063771123649, 0.4636476090008061])!
	assert result.array_equal(expected)
}

fn test_atanh() {
	a := vtl.from_1d([-0.5, 0, 0.5])!
	result := a.atanh()
	expected := vtl.from_1d([-0.5493061443340548, 0.0, 0.5493061443340548])!
	assert result.shape == expected.shape
	// Platform libm implementations can differ by a few ULPs.
	assert result.allclose(expected, rtol: 0.0, atol: 1e-15)!
}

fn test_cbrt() {
	a := vtl.from_1d([1.0, 2, 3])!
	result := a.cbrt()
	expected := vtl.from_1d([1.0, 1.2599210498948732, 1.4422495703074083])!
	assert result.array_equal(expected)
}

fn test_ceil() {
	a := vtl.from_1d([1.0, 2, 3])!
	result := a.ceil()
	expected := vtl.from_1d([1.0, 2.0, 3.0])!
	assert result.array_equal(expected)
}

fn test_cos() {
	a := vtl.from_1d([1.0, 2, 3])!
	result := a.cos()
	expected := vtl.from_1d([0.5403023058681398, -0.4161468365471424, -0.9899924966004454])!
	assert result.array_equal(expected)
}

fn test_cosh() {
	a := vtl.from_1d([1.0, 2, 3])!
	result := a.cosh()
	expected := vtl.from_1d([1.5430806348152437, 3.7621956910836314, 10.067661995777765])!
	assert result.array_equal(expected)
}

fn test_cot() {
	a := vtl.from_1d([1.0, 2, 3])!
	result := a.cot()
	expected := vtl.from_1d([0.6420926159343308, -0.45765755436028577, -7.015252551434534])!
	assert result.array_equal(expected)
}

fn test_degrees() {
	a := vtl.from_1d([1.0, 2, 3])!
	result := a.degrees()
	expected := vtl.from_1d([57.29577951308232, 114.59155902616465, 171.88733853924697])!
	assert result.array_equal(expected)
}

fn test_erf() {
	a := vtl.from_1d([1.0, 2, 3])!
	result := a.erf()
	expected := vtl.from_1d([0.8427007929497149, 0.9953222650189527, 0.9999779095030014])!
	assert result.array_equal(expected)
}

fn test_erfc() {
	a := vtl.from_1d([1.0, 2, 3])!
	result := a.erfc()
	expected := vtl.from_1d([0.15729920705028513, 0.004677734981047265, 2.2090496998585438e-05])!
	assert result.allclose(expected)!
}

fn test_exp() {
	a := vtl.from_1d([1.0, 2, 3])!
	result := a.exp()
	expected := vtl.from_1d([2.718281828459045, 7.38905609893065, 20.085536923187668])!
	// Dense f64 uses the vectorized vsl kernel (<= ~1.4 ulp, not correctly rounded).
	assert result.allclose(expected, rtol: 1e-15, atol: 0.0)!
}

fn test_exp2() {
	a := vtl.from_1d([1.0, 2, 3])!
	result := a.exp2()
	expected := vtl.from_1d([2.0, 4.0, 8.0])!
	assert result.array_equal(expected)
}

fn test_expm1() {
	a := vtl.from_1d([1.0, 2, 3])!
	result := a.expm1()
	expected := vtl.from_1d([1.718281828459045, 6.38905609893065, 19.085536923187668])!
	// Dense f64 uses the vectorized vsl kernel (<= ~1.4 ulp, not correctly rounded).
	assert result.allclose(expected, rtol: 1e-15, atol: 0.0)!
}

fn test_factorial() {
	a := vtl.from_1d([1.0, 2, 3])!
	result := a.factorial()
	expected := vtl.from_1d([1.0, 2.0, 6.0])!
	assert result.array_equal(expected)
}

fn test_floor() {
	a := vtl.from_1d([1.0, 2, 3])!
	result := a.floor()
	expected := vtl.from_1d([1.0, 2.0, 3.0])!
	assert result.array_equal(expected)
}

fn test_fmod() {
	a := vtl.from_1d([1.0, 2, 3])!
	b := vtl.from_1d([4.0, 5, 6])!
	result := a.fmod(b)!
	expected := vtl.from_1d([1.0, 2.0, 3.0])!
	assert result.array_equal(expected)
}

fn test_fmod_keeps_full_integer_precision_and_truncates_toward_zero() ! {
	values := vtl.from_1d[i64]([9007199254740993, -9007199254740993])!
	divisors := vtl.from_1d[i64]([2])!
	unsigned_values := vtl.from_1d[u64]([9007199254740993])!
	unsigned_divisor := vtl.from_1d[u64]([2])!

	assert values.fmod(divisors)!.to_array() == [i64(1), i64(-1)]
	assert unsigned_values.fmod(unsigned_divisor)!.to_array() == [u64(1)]
}

fn test_fmod_supports_float32_tensors() ! {
	values := vtl.from_1d[f32]([5.0, -5.0])!
	divisors := vtl.from_1d[f32]([2.0])!
	result := values.fmod(divisors)!

	assert result.dtype() == .float32
	assert result.to_array() == [f32(1.0), f32(-1.0)]
}

fn test_fmod_integer_zero_and_negative_one_divisors_are_safe() ! {
	minimum := i64(-9223372036854775807 - 1)
	values := vtl.from_1d[i64]([minimum, -5, 5])!
	divisors := vtl.from_1d[i64]([-1, 0, 0])!

	assert values.fmod(divisors)!.to_array() == [i64(0), i64(0), i64(0)]
}

fn test_fmod_float_preserves_ieee_results_and_signed_zero() ! {
	values := vtl.from_1d([5.0, -5.0, -0.0, math.inf(1), math.nan()])!
	divisors := vtl.from_1d([2.0])!
	result := values.fmod(divisors)!

	assert result.get_nth(0) == 1.0
	assert result.get_nth(1) == -1.0
	assert result.get_nth(2) == 0.0
	assert math.signbit(result.get_nth(2))
	assert math.is_nan(result.get_nth(3))
	assert math.is_nan(result.get_nth(4))
}

fn test_fmod_rejects_boolean_tensors() ! {
	values := vtl.from_1d([true, false])!
	if _ := values.fmod(values) {
		assert false, 'fmod must reject boolean tensors'
	}
}

fn test_gamma() {
	a := vtl.from_1d([1.0, 2, 3])!
	result := a.gamma()
	expected := vtl.from_1d([1.0, 1.0, 2.0])!
	assert result.array_equal(expected)
}

fn test_gcd() {
	a := vtl.from_1d([1.0, 2, 3])!
	b := vtl.from_1d([4.0, 5, 6])!
	result := a.gcd(b)!
	expected := vtl.from_1d([1.0, 1.0, 3.0])!
	assert result.array_equal(expected)
}

fn test_hypot() {
	a := vtl.from_1d([1.0, 2, 3])!
	b := vtl.from_1d([4.0, 5, 6])!
	result := a.hypot(b)!
	expected := vtl.from_1d([4.123105625617661, 5.385164807134504, 6.708203932499369])!
	assert result.allclose(expected)!
}

fn test_lcm() {
	a := vtl.from_1d([1.0, 2, 3])!
	b := vtl.from_1d([4.0, 5, 6])!
	result := a.lcm(b)!
	expected := vtl.from_1d([4.0, 10.0, 6.0])!
	assert result.array_equal(expected)
}

fn test_log() {
	a := vtl.from_1d([1.0, 2, 3])!
	result := a.log()
	expected := vtl.from_1d([0.0, 0.6931471805599453, 1.0986122886681096])!
	assert result.allclose(expected)!
}

fn test_log10() {
	a := vtl.from_1d([1.0, 2, 3])!
	result := a.log10()
	expected := vtl.from_1d([0.0, 0.30102999566398114, 0.4771212547196623])!
	assert result.allclose(expected)!
}

fn test_log1p() {
	a := vtl.from_1d([1.0, 2, 3])!
	result := a.log1p()
	expected := vtl.from_1d([0.6931471805599453, 1.0986122886681096, 1.3862943611198906])!
	assert result.shape == expected.shape
	// Platform libm implementations can differ by a few ULPs.
	assert result.allclose(expected, rtol: 0.0, atol: 1e-15)!
}

fn test_log2() {
	a := vtl.from_1d([1.0, 2, 3])!
	result := a.log2()
	expected := vtl.from_1d([0.0, 1.0, 1.5849625007211563])!
	assert result.allclose(expected)!
}

fn test_log_factorial() {
	a := vtl.from_1d([1.0, 2, 3])!
	result := a.log_factorial()
	expected := vtl.from_1d([0.0, 0.6931471805599453, 1.791759469228055])!
	assert result.array_equal(expected)
}

fn test_log_gamma() {
	a := vtl.from_1d([1.0, 2, 3])!
	result := a.log_gamma()
	expected := vtl.from_1d([0.0, 0.0, 0.6931471805599453])!
	assert result.array_equal(expected)
}

fn test_log_n() {
	a := vtl.from_1d([1.0, 2, 3])!
	b := vtl.from_1d([4.0, 5, 6])!
	result := a.log_n(b)!
	expected := vtl.from_1d([0.0, 0.43067655807339306, 0.6131471927654584])!
	assert result.allclose(expected)!
}

fn test_max() {
	a := vtl.from_1d([1.0, 2, 3])!
	b := vtl.from_1d([4.0, 5, 6])!
	result := a.max(b)!
	expected := vtl.from_1d([4.0, 5.0, 6.0])!
	assert result.array_equal(expected)
}

fn test_min() {
	a := vtl.from_1d([1.0, 2, 3])!
	b := vtl.from_1d([4.0, 5, 6])!
	result := a.min(b)!
	expected := vtl.from_1d([1.0, 2.0, 3.0])!
	assert result.array_equal(expected)
}

fn test_elementwise_extrema_follow_numpy_nan_and_zero_rules() {
	nan := math.nan()
	left := vtl.from_1d([nan, 1.0, nan, 0.0, -0.0])!
	right := vtl.from_1d([2.0, nan, nan, -0.0, 0.0])!
	maximum := left.max(right)!
	minimum := left.min(right)!
	fmaximum := left.fmax(right)!
	fminimum := left.fmin(right)!

	assert math.is_nan(maximum.get_nth(0))
	assert math.is_nan(maximum.get_nth(1))
	assert math.is_nan(maximum.get_nth(2))
	assert math.is_nan(minimum.get_nth(0))
	assert math.is_nan(minimum.get_nth(1))
	assert math.is_nan(minimum.get_nth(2))
	assert fmaximum.to_array()[0..2] == [2.0, 1.0]
	assert fminimum.to_array()[0..2] == [2.0, 1.0]
	assert math.is_nan(fmaximum.get_nth(2))
	assert math.is_nan(fminimum.get_nth(2))
	assert math.signbit(maximum.get_nth(3))
	assert !math.signbit(maximum.get_nth(4))
	assert math.signbit(minimum.get_nth(3))
	assert !math.signbit(minimum.get_nth(4))
	assert !math.signbit(fmaximum.get_nth(3))
	assert !math.signbit(fmaximum.get_nth(4))
	assert math.signbit(fminimum.get_nth(3))
	assert math.signbit(fminimum.get_nth(4))
}

fn test_maximum_f64_handles_empty_contiguous_inputs() {
	left := vtl.from_array[f64]([], [0])!
	right := vtl.from_array[f64]([], [0])!
	result := left.max(right)!
	assert result.shape == [0]
	assert result.size == 0
}

fn test_elementwise_extrema_f32_preserve_nan_and_zero_rules() {
	nan := f32(math.nan())
	left := vtl.from_1d[f32]([nan, 1.0, nan, 0.0, -0.0])!
	right := vtl.from_1d[f32]([2.0, nan, nan, -0.0, 0.0])!
	maximum := left.max(right)!
	minimum := left.min(right)!
	fmaximum := left.fmax(right)!
	fminimum := left.fmin(right)!

	assert math.is_nan(f64(maximum.get_nth(0)))
	assert math.is_nan(f64(maximum.get_nth(1)))
	assert math.is_nan(f64(minimum.get_nth(2)))
	assert fmaximum.get_nth(0) == f32(2.0)
	assert fmaximum.get_nth(1) == f32(1.0)
	assert fminimum.get_nth(0) == f32(2.0)
	assert fminimum.get_nth(1) == f32(1.0)
	assert math.is_nan(f64(fmaximum.get_nth(2)))
	assert math.is_nan(f64(fminimum.get_nth(2)))
	assert math.signbit(f64(maximum.get_nth(3)))
	assert !math.signbit(f64(maximum.get_nth(4)))
	assert math.signbit(f64(minimum.get_nth(3)))
	assert !math.signbit(f64(minimum.get_nth(4)))
	assert !math.signbit(f64(fmaximum.get_nth(3)))
	assert !math.signbit(f64(fmaximum.get_nth(4)))
	assert math.signbit(f64(fminimum.get_nth(3)))
	assert math.signbit(f64(fminimum.get_nth(4)))
	empty_left := vtl.from_array[f32]([], [0])!
	empty_right := vtl.from_array[f32]([], [0])!
	empty_maximum := empty_left.max(empty_right)!
	assert empty_maximum.shape == [0]
	assert empty_maximum.size == 0
}

fn test_elementwise_extrema_broadcast_views_and_boolean_values() {
	values := vtl.from_2d([[1, 4], [3, 2]])!
	transposed := values.transpose([1, 0])!
	limits := vtl.from_1d([2, 3])!
	assert transposed.max(limits)!.to_array() == [2, 3, 4, 3]
	assert transposed.min(limits)!.to_array() == [1, 3, 2, 2]

	left := vtl.from_1d([true, false, false])!
	right := vtl.from_1d([false, true, false])!
	assert left.max(right)!.to_array() == [true, true, false]
	assert left.min(right)!.to_array() == [false, false, false]
}

fn test_elementwise_extrema_follow_numpy_complex_ordering_and_nan_rules() {
	left := vtl.from_1d([
		vcomplex.Complex{ re: 1.0, im: 2.0 },
		vcomplex.Complex{ re: 1.0, im: 1.0 },
		vcomplex.Complex{ re: math.nan(), im: 1.0 },
	])!
	right := vtl.from_1d([
		vcomplex.Complex{ re: 1.0, im: 1.0 },
		vcomplex.Complex{ re: 1.0, im: 2.0 },
		vcomplex.Complex{ re: 2.0, im: 0.0 },
	])!

	maximum := left.max(right)!
	minimum := left.min(right)!
	fmaximum := left.fmax(right)!
	fminimum := left.fmin(right)!
	assert maximum.to_array()[0..2] == [left.get_nth(0), right.get_nth(1)]
	assert minimum.to_array()[0..2] == [right.get_nth(0), left.get_nth(1)]
	assert math.is_nan(maximum.get_nth(2).re)
	assert fmaximum.get_nth(2) == right.get_nth(2)
	assert fminimum.get_nth(2) == right.get_nth(2)

	zero_left := vtl.from_1d([
		vcomplex.Complex{ re: 0.0, im: 0.0 },
		vcomplex.Complex{ re: -0.0, im: 0.0 },
	])!
	zero_right := vtl.from_1d([
		vcomplex.Complex{ re: -0.0, im: 0.0 },
		vcomplex.Complex{ re: 0.0, im: 0.0 },
	])!
	zero_maximum := zero_left.max(zero_right)!
	assert !math.signbit(zero_maximum.get_nth(0).re)
	assert math.signbit(zero_maximum.get_nth(1).re)
}

fn test_pow() {
	a := vtl.from_1d([1.0, 2, 3])!
	b := vtl.from_1d([4.0, 5, 6])!
	result := a.pow(b)!
	expected := vtl.from_1d([1.0, 32.0, 729.0])!
	assert result.array_equal(expected)
}

fn test_pow10() {
	a := vtl.from_1d([1.0, 2, 3])!
	result := a.pow10()
	expected := vtl.from_1d([10.0, 100.0, 1000.0])!
	assert result.array_equal(expected)
}

fn test_radians() {
	a := vtl.from_1d([1.0, 2, 3])!
	result := a.radians()
	expected := vtl.from_1d([0.017453292519943295, 0.03490658503988659, 0.05235987755982989])!
	assert result.array_equal(expected)
}

fn test_round() {
	a := vtl.from_1d([1.0, 2, 3])!
	result := a.round()
	expected := vtl.from_1d([1.0, 2.0, 3.0])!
	assert result.array_equal(expected)
}

fn test_round_decimals_uses_ties_to_even() {
	values := vtl.from_1d([2.5, 3.5, -2.5, -3.5])!
	result := values.round_decimals(0)
	expected := vtl.from_1d([2.0, 4.0, -2.0, -4.0])!
	assert result.array_equal(expected)
}

fn test_round_decimals_supports_positive_and_negative_places() {
	decimal_values := vtl.from_1d([1.234, 1.235, -1.235])!
	decimal_result := decimal_values.round_decimals(2)
	decimal_expected := vtl.from_1d([1.23, 1.24, -1.24])!
	assert decimal_result.allclose(decimal_expected, atol: 1e-14, rtol: 0.0)!
	place_values := vtl.from_1d([12.5, 25.0, 125.0, 135.0])!
	place_result := place_values.round_decimals(-1)
	place_expected := vtl.from_1d([10.0, 20.0, 120.0, 140.0])!
	assert place_result.array_equal(place_expected)
}

fn test_round_decimals_handles_non_finite_and_integer_values() {
	values := vtl.from_1d([1.0, math.inf(1), math.inf(-1), math.nan()])!
	result := values.round_decimals(2)
	assert result.get([0]) == 1.0
	assert result.get([1]) == math.inf(1)
	assert result.get([2]) == math.inf(-1)
	assert math.is_nan(result.get([3]))
	integers := vtl.from_1d([123, -456])!
	assert integers.round_decimals(-2).to_array() == [123, -456]
	large := vtl.from_1d([1.7e308])!
	assert large.round_decimals(308).to_array() == [1.7e308]
	assert large.round_decimals(-309).to_array() == [0.0]
}

fn test_nan_to_num_uses_finite_limits_for_f64_and_f32() {
	values := vtl.from_1d([math.nan(), math.inf(1), math.inf(-1), 2.5])!
	result := values.nan_to_num()
	assert result.get([0]) == 0.0
	assert result.get([1]) == math.max_f64
	assert result.get([2]) == -math.max_f64
	assert result.get([3]) == 2.5
	f32_values := vtl.from_1d([f32(math.nan()), f32(math.inf(1)), f32(math.inf(-1))])!
	f32_result := f32_values.nan_to_num()
	assert f32_result.get([0]) == 0.0
	assert f32_result.get([1]) == f32(math.max_f32)
	assert f32_result.get([2]) == f32(-math.max_f32)
}

fn test_nan_to_num_accepts_custom_replacements_and_preserves_integers() {
	values := vtl.from_1d([math.nan(), math.inf(1), math.inf(-1), 3.0])!
	result := values.nan_to_num(nan: -2.0, posinf: 9.0, neginf: -7.0)
	expected := vtl.from_1d([-2.0, 9.0, -7.0, 3.0])!
	assert result.array_equal(expected)
	integers := vtl.from_1d([1, -2, 3])!
	assert integers.nan_to_num().to_array() == [1, -2, 3]
}

fn test_sin() {
	a := vtl.from_1d([1.0, 2, 3])!
	result := a.sin()
	expected := vtl.from_1d([0.8414709848078965, 0.9092974268256817, 0.1411200080598672])!
	assert result.array_equal(expected)
}

fn test_sinh() {
	a := vtl.from_1d([1.0, 2, 3])!
	result := a.sinh()
	expected := vtl.from_1d([1.1752011936438014, 3.626860407847019, 10.017874927409903])!
	assert result.array_equal(expected)
}

fn test_sqrt() {
	a := vtl.from_1d([1.0, 2, 3])!
	result := a.sqrt()
	expected := vtl.from_1d([1.0, 1.414213562373095, 1.7320508075688772])!
	assert result.allclose(expected)!
}

fn test_tan() {
	a := vtl.from_1d([1.0, 2, 3])!
	result := a.tan()
	expected := vtl.from_1d([1.557407724654902, -2.185039863261519, -0.1425465430742778])!
	assert result.array_equal(expected)
}

fn test_tanh() {
	a := vtl.from_1d([1.0, 2, 3])!
	result := a.tanh()
	expected := vtl.from_1d([0.7615941559557649, 0.9640275800758169, 0.9950547536867305])!
	// Dense f64 uses the vectorized vsl kernel (<= ~1.4 ulp, not correctly rounded).
	assert result.allclose(expected, rtol: 1e-15, atol: 0.0)!
}

fn test_trunc() {
	a := vtl.from_1d([1.0, 2, 3])!
	result := a.trunc()
	expected := vtl.from_1d([1.0, 2.0, 3.0])!
	assert result.array_equal(expected)
}
