module vtl

import math
import math.complex as vcomplex

// NanToNumConfig contains replacement values for non-finite floating-point
// tensor elements. Missing infinity replacements use the type's finite limits.
@[params]
pub struct NanToNumConfig {
pub:
	nan    f64
	posinf ?f64
	neginf ?f64
}

// nan_to_num replaces NaN and positive or negative infinity in floating-point
// tensors. Complex values are handled component-wise; other types are copied.
pub fn (t &Tensor[T]) nan_to_num[T](params NanToNumConfig) &Tensor[T] {
	$if T is f64 {
		positive_infinity := params.posinf or { math.max_f64 }
		negative_infinity := params.neginf or { -math.max_f64 }
		return t.map_values(fn [params, positive_infinity, negative_infinity] [T](value T) T {
			if math.is_nan(value) {
				return T(params.nan)
			}
			if math.is_inf(value, 1) {
				return T(positive_infinity)
			}
			if math.is_inf(value, -1) {
				return T(negative_infinity)
			}
			return value
		})
	} $else $if T is f32 {
		positive_infinity := params.posinf or { f64(math.max_f32) }
		negative_infinity := params.neginf or { -f64(math.max_f32) }
		return t.map_values(fn [params, positive_infinity, negative_infinity] [T](value T) T {
			if math.is_nan(f64(value)) {
				return T(params.nan)
			}
			if math.is_inf(f64(value), 1) {
				return T(positive_infinity)
			}
			if math.is_inf(f64(value), -1) {
				return T(negative_infinity)
			}
			return value
		})
	} $else $if T is vcomplex.Complex {
		return nan_to_num_complex(t, params)
	} $else {
		return t.copy(.row_major)
	}
}

fn nan_to_num_complex(t &Tensor[vcomplex.Complex], params NanToNumConfig) &Tensor[vcomplex.Complex] {
	positive_infinity := params.posinf or { math.max_f64 }
	negative_infinity := params.neginf or { -math.max_f64 }
	return t.map_values(fn [params, positive_infinity, negative_infinity] (value vcomplex.Complex) vcomplex.Complex {
		return vcomplex.Complex{
			re: nan_to_num_component(value.re, params.nan, positive_infinity, negative_infinity)
			im: nan_to_num_component(value.im, params.nan, positive_infinity, negative_infinity)
		}
	})
}

@[inline]
fn nan_to_num_component(value f64, nan f64, positive_infinity f64, negative_infinity f64) f64 {
	if math.is_nan(value) {
		return nan
	}
	if math.is_inf(value, 1) {
		return positive_infinity
	}
	if math.is_inf(value, -1) {
		return negative_infinity
	}
	return value
}

// sign returns the elementwise sign of each value: -1, 0, or 1. Floating-point
// NaNs remain NaN. Complex values return their normalized phase, matching
// NumPy 2.0 and later.
pub fn (t &Tensor[T]) sign[T]() &Tensor[T] {
	$if T is vcomplex.Complex {
		return t.map_values(fn (value vcomplex.Complex) vcomplex.Complex {
			return complex_sign(value)
		})
	} $else {
		return t.map_values(fn [T](value T) T {
			$if T is f32 || T is f64 {
				if math.is_nan(f64(value)) {
					return value
				}
			}
			if value < cast[T](0) {
				return cast[T](-1)
			}
			if value > cast[T](0) {
				return cast[T](1)
			}
			return cast[T](0)
		})
	}
}

fn complex_sign(value vcomplex.Complex) vcomplex.Complex {
	if math.is_nan(value.re) || math.is_nan(value.im) {
		return vcomplex.Complex{
			re: math.nan()
			im: math.nan()
		}
	}
	real_infinite := math.is_inf(value.re, 0)
	imag_infinite := math.is_inf(value.im, 0)
	if real_infinite || imag_infinite {
		if real_infinite && imag_infinite {
			return vcomplex.Complex{
				re: math.nan()
				im: math.nan()
			}
		}
		if real_infinite {
			return vcomplex.Complex{
				re: if math.signbit(value.re) { -1.0 } else { 1.0 }
			}
		}
		return vcomplex.Complex{
			im: if math.signbit(value.im) { -1.0 } else { 1.0 }
		}
	}
	magnitude := math.hypot(value.re, value.im)
	if magnitude == 0.0 {
		return vcomplex.Complex{}
	}
	return vcomplex.Complex{
		re: value.re / magnitude
		im: value.im / magnitude
	}
}

// heaviside returns 0 for negative values, 1 for positive values, and x1 for
// zero values. Floating-point NaNs remain NaN.
pub fn (t &Tensor[T]) heaviside[T](x1 T) &Tensor[T] {
	return t.map_values(fn [x1] [T](value T) T {
		$if T is f32 || T is f64 {
			if math.is_nan(f64(value)) {
				return value
			}
		}
		if value < cast[T](0) {
			return cast[T](0)
		}
		if value > cast[T](0) {
			return cast[T](1)
		}
		return x1
	})
}

// clip limits tensor values to the inclusive scalar interval [min_value, max_value].
// The tensor element type is preserved; NaN values remain NaN.
pub fn (t &Tensor[T]) clip[T](min_value T, max_value T) !&Tensor[T] {
	if min_value > max_value {
		return error('clip bounds must be ordered and not NaN')
	}
	$if T is f64 || T is f32 {
		if math.is_nan(f64(min_value)) || math.is_nan(f64(max_value)) {
			return error('clip bounds must be ordered and not NaN')
		}
	}
	return t.map_values(fn [min_value, max_value] [T](value T) T {
		$if T is f64 || T is f32 {
			if math.is_nan(f64(value)) {
				return value
			}
		}
		if value < min_value {
			return min_value
		}
		if value > max_value {
			return max_value
		}
		return value
	})
}

// clip_tensor clamps values using broadcastable lower and upper bounds. It
// computes the result in one pass so callers do not need separate maximum and
// minimum tensors or intermediate results. Stride-based offsets avoid creating
// per-element coordinate arrays, including when an input is a view.
pub fn clip_tensor[T](t &Tensor[T], lower &Tensor[T], upper &Tensor[T]) !&Tensor[T] {
	shape := broadcast_shapes(t.shape, lower.shape, upper.shape)!
	values := t.broadcast_to(shape)!
	lower_values := lower.broadcast_to(shape)!
	upper_values := upper.broadcast_to(shape)!
	mut result := empty[T](shape, memory: .row_major)
	for index in 0 .. result.size {
		value_offset := broadcast_tensor_offset(index, shape, values.strides)
		lower_offset := broadcast_tensor_offset(index, shape, lower_values.strides)
		upper_offset := broadcast_tensor_offset(index, shape, upper_values.strides)
		value := values.data.data[value_offset]
		min_value := lower_values.data.data[lower_offset]
		max_value := upper_values.data.data[upper_offset]
		if min_value > max_value {
			return error('clip_tensor lower bound exceeds upper bound at flat index ${index}')
		}
		$if T is f32 || T is f64 {
			if math.is_nan(f64(min_value)) || math.is_nan(f64(max_value)) {
				return error('clip_tensor bounds must not be NaN at flat index ${index}')
			}
			if math.is_nan(f64(value)) {
				result.data.data[index] = value
				continue
			}
		}
		result.data.data[index] = if value < min_value {
			min_value
		} else if value > max_value {
			max_value
		} else {
			value
		}
	}
	return result
}

@[direct_array_access; inline]
fn broadcast_tensor_offset(index int, shape []int, strides []int) int {
	mut offset := 0
	mut remaining := index
	for axis := shape.len - 1; axis >= 0; axis-- {
		coordinate := remaining % shape[axis]
		remaining /= shape[axis]
		stride := strides[axis]
		offset += coordinate * stride
		if stride < 0 {
			offset += shape[axis] - 1
		}
	}
	return offset
}

// abs returns the elementwise abs of an tensor

// abs exposes this operation as part of the public API.

// abs exposes this operation as part of the public API.
@[inline]
pub fn (t &Tensor[T]) abs[T]() &Tensor[T] {
	$if T is $int || T is $float {
		if is_dense_linear(t) {
			mut ret := tensor_like_overwrite[T](t)
			$if T is f32 || T is f64 {
				for i in 0 .. t.size {
					ret.data.data[i] = T(math.abs(f64(t.data.data[i])))
				}
			} $else $if T is i8 || T is i16 || T is i32 || T is i64 || T is int {
				for i in 0 .. t.size {
					x := t.data.data[i]
					ret.data.data[i] = if x < 0 { -x } else { x }
				}
			} $else {
				for i in 0 .. t.size {
					ret.data.data[i] = t.data.data[i]
				}
			}
			return ret
		}
	}
	return t.map_values(fn [T](x T) T {
		$if T is i8 || T is i16 || T is i32 || T is i64 || T is int {
			return if x < 0 { -x } else { x }
		} $else $if T is u8 || T is u16 || T is u32 || T is u64 {
			return x
		} $else {
			return cast[T](math.abs(td(x).f64()))
		}
	})
}

// acos returns the elementwise acos of an tensor

// acos exposes this operation as part of the public API.

// acos exposes this operation as part of the public API.
@[inline]
pub fn (t &Tensor[T]) acos[T]() &Tensor[T] {
	if t.is_row_major_contiguous() && t.data.data.len == t.size {
		mut ret := tensor_like[T](t)
		$if T is f64 {
			for i in 0 .. t.size {
				ret.data.data[i] = math.acos(t.data.data[i])
			}
		} $else $if T is f32 {
			for i in 0 .. t.size {
				ret.data.data[i] = f32(math.acos(f64(t.data.data[i])))
			}
		} $else {
			for i in 0 .. t.size {
				ret.data.data[i] = cast[T](math.acos(td(t.data.data[i]).f64()))
			}
		}
		return ret
	}
	return t.map_values(fn [T](x T) T {
		return cast[T](math.acos(td(x).f64()))
	})
}

// acosh returns the elementwise acosh of an tensor

// acosh exposes this operation as part of the public API.

// acosh exposes this operation as part of the public API.
@[inline]
pub fn (t &Tensor[T]) acosh[T]() &Tensor[T] {
	if t.is_row_major_contiguous() && t.data.data.len == t.size {
		mut ret := tensor_like[T](t)
		$if T is f64 {
			for i in 0 .. t.size {
				ret.data.data[i] = math.acosh(t.data.data[i])
			}
		} $else $if T is f32 {
			for i in 0 .. t.size {
				ret.data.data[i] = f32(math.acosh(f64(t.data.data[i])))
			}
		} $else {
			for i in 0 .. t.size {
				ret.data.data[i] = cast[T](math.acosh(td(t.data.data[i]).f64()))
			}
		}
		return ret
	}
	return t.map_values(fn [T](x T) T {
		return cast[T](math.acosh(td(x).f64()))
	})
}

// asin returns the elementwise asin of an tensor

// asin exposes this operation as part of the public API.

// asin exposes this operation as part of the public API.
@[inline]
pub fn (t &Tensor[T]) asin[T]() &Tensor[T] {
	if t.is_row_major_contiguous() && t.data.data.len == t.size {
		mut ret := tensor_like[T](t)
		$if T is f64 {
			for i in 0 .. t.size {
				ret.data.data[i] = math.asin(t.data.data[i])
			}
		} $else $if T is f32 {
			for i in 0 .. t.size {
				ret.data.data[i] = f32(math.asin(f64(t.data.data[i])))
			}
		} $else {
			for i in 0 .. t.size {
				ret.data.data[i] = cast[T](math.asin(td(t.data.data[i]).f64()))
			}
		}
		return ret
	}
	return t.map_values(fn [T](x T) T {
		return cast[T](math.asin(td(x).f64()))
	})
}

// asinh returns the elementwise asinh of an tensor

// asinh exposes this operation as part of the public API.

// asinh exposes this operation as part of the public API.
@[inline]
pub fn (t &Tensor[T]) asinh[T]() &Tensor[T] {
	if t.is_row_major_contiguous() && t.data.data.len == t.size {
		mut ret := tensor_like[T](t)
		$if T is f64 {
			for i in 0 .. t.size {
				ret.data.data[i] = math.asinh(t.data.data[i])
			}
		} $else $if T is f32 {
			for i in 0 .. t.size {
				ret.data.data[i] = f32(math.asinh(f64(t.data.data[i])))
			}
		} $else {
			for i in 0 .. t.size {
				ret.data.data[i] = cast[T](math.asinh(td(t.data.data[i]).f64()))
			}
		}
		return ret
	}
	return t.map_values(fn [T](x T) T {
		return cast[T](math.asinh(td(x).f64()))
	})
}

// atan returns the elementwise atan of an tensor

// atan exposes this operation as part of the public API.

// atan exposes this operation as part of the public API.
@[inline]
pub fn (t &Tensor[T]) atan[T]() &Tensor[T] {
	if t.is_row_major_contiguous() && t.data.data.len == t.size {
		mut ret := tensor_like[T](t)
		$if T is f64 {
			for i in 0 .. t.size {
				ret.data.data[i] = math.atan(t.data.data[i])
			}
		} $else $if T is f32 {
			for i in 0 .. t.size {
				ret.data.data[i] = f32(math.atan(f64(t.data.data[i])))
			}
		} $else {
			for i in 0 .. t.size {
				ret.data.data[i] = cast[T](math.atan(td(t.data.data[i]).f64()))
			}
		}
		return ret
	}
	return t.map_values(fn [T](x T) T {
		return cast[T](math.atan(td(x).f64()))
	})
}

// atan2 returns the atan2 elementwise of two tensors

// atan2 exposes this operation as part of the public API.

// atan2 exposes this operation as part of the public API.
@[inline]
pub fn (a &Tensor[T]) atan2[T](b &Tensor[T]) !&Tensor[T] {
	return a.nmap([b], fn [T](xs []T, _ []int) T {
		x := xs[0]
		y := xs[1]
		return cast[T](math.atan2(td(x).f64(), td(y).f64()))
	})
}

// atanh returns the elementwise atanh of an tensor

// atanh exposes this operation as part of the public API.

// atanh exposes this operation as part of the public API.
@[inline]
pub fn (t &Tensor[T]) atanh[T]() &Tensor[T] {
	if t.is_row_major_contiguous() && t.data.data.len == t.size {
		mut ret := tensor_like[T](t)
		$if T is f64 {
			for i in 0 .. t.size {
				ret.data.data[i] = math.atanh(t.data.data[i])
			}
		} $else $if T is f32 {
			for i in 0 .. t.size {
				ret.data.data[i] = f32(math.atanh(f64(t.data.data[i])))
			}
		} $else {
			for i in 0 .. t.size {
				ret.data.data[i] = cast[T](math.atanh(td(t.data.data[i]).f64()))
			}
		}
		return ret
	}
	return t.map_values(fn [T](x T) T {
		return cast[T](math.atanh(td(x).f64()))
	})
}

// cbrt returns the elementwise cbrt of an tensor

// cbrt exposes this operation as part of the public API.

// cbrt exposes this operation as part of the public API.
@[inline]
pub fn (t &Tensor[T]) cbrt[T]() &Tensor[T] {
	if t.is_row_major_contiguous() && t.data.data.len == t.size {
		mut ret := tensor_like[T](t)
		$if T is f64 {
			for i in 0 .. t.size {
				ret.data.data[i] = math.cbrt(t.data.data[i])
			}
		} $else $if T is f32 {
			for i in 0 .. t.size {
				ret.data.data[i] = f32(math.cbrt(f64(t.data.data[i])))
			}
		} $else {
			for i in 0 .. t.size {
				ret.data.data[i] = cast[T](math.cbrt(td(t.data.data[i]).f64()))
			}
		}
		return ret
	}
	return t.map_values(fn [T](x T) T {
		return cast[T](math.cbrt(td(x).f64()))
	})
}

// ceil returns the elementwise ceil of an tensor

// ceil exposes this operation as part of the public API.

// ceil exposes this operation as part of the public API.
@[inline]
pub fn (t &Tensor[T]) ceil[T]() &Tensor[T] {
	return t.map_values(fn [T](x T) T {
		return cast[T](math.ceil(td(x).f64()))
	})
}

// cos returns the elementwise cos of an tensor

// cos exposes this operation as part of the public API.

// cos exposes this operation as part of the public API.
@[inline]
pub fn (t &Tensor[T]) cos[T]() &Tensor[T] {
	if t.is_row_major_contiguous() && t.data.data.len == t.size {
		mut ret := tensor_like[T](t)
		$if T is f64 {
			for i in 0 .. t.size {
				ret.data.data[i] = math.cos(t.data.data[i])
			}
		} $else $if T is f32 {
			for i in 0 .. t.size {
				ret.data.data[i] = f32(math.cos(f64(t.data.data[i])))
			}
		} $else {
			for i in 0 .. t.size {
				ret.data.data[i] = cast[T](math.cos(td(t.data.data[i]).f64()))
			}
		}
		return ret
	}
	return t.map_values(fn [T](x T) T {
		return cast[T](math.cos(td(x).f64()))
	})
}

// cosh returns the elementwise cosh of an tensor

// cosh exposes this operation as part of the public API.

// cosh exposes this operation as part of the public API.
@[inline]
pub fn (t &Tensor[T]) cosh[T]() &Tensor[T] {
	if t.is_row_major_contiguous() && t.data.data.len == t.size {
		mut ret := tensor_like[T](t)
		$if T is f64 {
			for i in 0 .. t.size {
				ret.data.data[i] = math.cosh(t.data.data[i])
			}
		} $else $if T is f32 {
			for i in 0 .. t.size {
				ret.data.data[i] = f32(math.cosh(f64(t.data.data[i])))
			}
		} $else {
			for i in 0 .. t.size {
				ret.data.data[i] = cast[T](math.cosh(td(t.data.data[i]).f64()))
			}
		}
		return ret
	}
	return t.map_values(fn [T](x T) T {
		return cast[T](math.cosh(td(x).f64()))
	})
}

// cot returns the elementwise cot of an tensor

// cot exposes this operation as part of the public API.

// cot exposes this operation as part of the public API.
@[inline]
pub fn (t &Tensor[T]) cot[T]() &Tensor[T] {
	return t.map_values(fn [T](x T) T {
		return cast[T](math.cot(td(x).f64()))
	})
}

// degrees returns the elementwise degrees of an tensor

// degrees exposes this operation as part of the public API.

// degrees exposes this operation as part of the public API.
@[inline]
pub fn (t &Tensor[T]) degrees[T]() &Tensor[T] {
	return t.map_values(fn [T](x T) T {
		return cast[T](math.degrees(td(x).f64()))
	})
}

// erf returns the elementwise erf of an tensor

// erf exposes this operation as part of the public API.

// erf exposes this operation as part of the public API.
@[inline]
pub fn (t &Tensor[T]) erf[T]() &Tensor[T] {
	if t.is_row_major_contiguous() && t.data.data.len == t.size {
		mut ret := tensor_like[T](t)
		$if T is f64 {
			for i in 0 .. t.size {
				ret.data.data[i] = math.erf(t.data.data[i])
			}
		} $else $if T is f32 {
			for i in 0 .. t.size {
				ret.data.data[i] = f32(math.erf(f64(t.data.data[i])))
			}
		} $else {
			for i in 0 .. t.size {
				ret.data.data[i] = cast[T](math.erf(td(t.data.data[i]).f64()))
			}
		}
		return ret
	}
	return t.map_values(fn [T](x T) T {
		return cast[T](math.erf(td(x).f64()))
	})
}

// erfc returns the elementwise erfc of an tensor

// erfc exposes this operation as part of the public API.

// erfc exposes this operation as part of the public API.
@[inline]
pub fn (t &Tensor[T]) erfc[T]() &Tensor[T] {
	if t.is_row_major_contiguous() && t.data.data.len == t.size {
		mut ret := tensor_like[T](t)
		$if T is f64 {
			for i in 0 .. t.size {
				ret.data.data[i] = math.erfc(t.data.data[i])
			}
		} $else $if T is f32 {
			for i in 0 .. t.size {
				ret.data.data[i] = f32(math.erfc(f64(t.data.data[i])))
			}
		} $else {
			for i in 0 .. t.size {
				ret.data.data[i] = cast[T](math.erfc(td(t.data.data[i]).f64()))
			}
		}
		return ret
	}
	return t.map_values(fn [T](x T) T {
		return cast[T](math.erfc(td(x).f64()))
	})
}

// exp returns the elementwise exp of an tensor
// On dense f64/f32 tensors the result comes from the vsl AVX2+FMA array kernel
// (pure-V fallback elsewhere): <= ~1.4 ulp from the true value, so it may differ
// from math.exp in the last bits; NaN/Inf/signed zeros match. Strided and other
// dtypes use the generic path.

// exp exposes this operation as part of the public API.

// exp exposes this operation as part of the public API.
@[inline]
pub fn (t &Tensor[T]) exp[T]() &Tensor[T] {
	if out := unary_vmath_dense[T](t, .exp) {
		return out
	}
	if t.is_row_major_contiguous() && t.data.data.len == t.size {
		mut ret := tensor_like_overwrite[T](t)
		$if T is f64 {
			for i in 0 .. t.size {
				ret.data.data[i] = math.exp(t.data.data[i])
			}
		} $else $if T is f32 {
			for i in 0 .. t.size {
				ret.data.data[i] = f32(math.exp(f64(t.data.data[i])))
			}
		} $else {
			for i in 0 .. t.size {
				ret.data.data[i] = cast[T](math.exp(td(t.data.data[i]).f64()))
			}
		}
		return ret
	}
	return t.map_values(fn [T](x T) T {
		return cast[T](math.exp(td(x).f64()))
	})
}

// exp2 returns the elementwise exp2 of an tensor

// exp2 exposes this operation as part of the public API.

// exp2 exposes this operation as part of the public API.
@[inline]
pub fn (t &Tensor[T]) exp2[T]() &Tensor[T] {
	if t.is_row_major_contiguous() && t.data.data.len == t.size {
		mut ret := tensor_like[T](t)
		$if T is f64 {
			for i in 0 .. t.size {
				ret.data.data[i] = math.exp2(t.data.data[i])
			}
		} $else $if T is f32 {
			for i in 0 .. t.size {
				ret.data.data[i] = f32(math.exp2(f64(t.data.data[i])))
			}
		} $else {
			for i in 0 .. t.size {
				ret.data.data[i] = cast[T](math.exp2(td(t.data.data[i]).f64()))
			}
		}
		return ret
	}
	return t.map_values(fn [T](x T) T {
		return cast[T](math.exp2(td(x).f64()))
	})
}

// expm1 returns the elementwise expm1 of an tensor
// On dense f64/f32 tensors the result comes from the vsl AVX2+FMA array kernel
// (pure-V fallback elsewhere): <= ~1.4 ulp from the true value, so it may differ
// from math.expm1 in the last bits; NaN/Inf/signed zeros match. Strided and other
// dtypes use the generic path.

// expm1 exposes this operation as part of the public API.

// expm1 exposes this operation as part of the public API.
@[inline]
pub fn (t &Tensor[T]) expm1[T]() &Tensor[T] {
	if out := unary_vmath_dense[T](t, .expm1) {
		return out
	}
	if t.is_row_major_contiguous() && t.data.data.len == t.size {
		mut ret := tensor_like[T](t)
		$if T is f64 {
			for i in 0 .. t.size {
				ret.data.data[i] = math.expm1(t.data.data[i])
			}
		} $else $if T is f32 {
			for i in 0 .. t.size {
				ret.data.data[i] = f32(math.expm1(f64(t.data.data[i])))
			}
		} $else {
			for i in 0 .. t.size {
				ret.data.data[i] = cast[T](math.expm1(td(t.data.data[i]).f64()))
			}
		}
		return ret
	}
	return t.map_values(fn [T](x T) T {
		return cast[T](math.expm1(td(x).f64()))
	})
}

// f32_bits returns the elementwise f32_bits of an tensor

// f32_bits exposes this operation as part of the public API.

// f32_bits exposes this operation as part of the public API.
@[inline]
pub fn (t &Tensor[T]) f32_bits[T]() &Tensor[T] {
	return t.map_values(fn [T](x T) T {
		return cast[T](math.f32_bits(td(x).f32()))
	})
}

// f32_from_bits returns the elementwise f32_from_bits of an tensor

// f32_from_bits exposes this operation as part of the public API.

// f32_from_bits exposes this operation as part of the public API.
@[inline]
pub fn (t &Tensor[T]) f32_from_bits[T]() &Tensor[T] {
	return t.map_values(fn [T](x T) T {
		return cast[T](math.f32_from_bits(td(x).u32()))
	})
}

// f64_bits returns the elementwise f64_bits of an tensor

// f64_bits exposes this operation as part of the public API.

// f64_bits exposes this operation as part of the public API.
@[inline]
pub fn (t &Tensor[T]) f64_bits[T]() &Tensor[T] {
	return t.map_values(fn [T](x T) T {
		return cast[T](math.f64_bits(td(x).f64()))
	})
}

// f64_from_bits returns the elementwise f64_from_bits of an tensor

// f64_from_bits exposes this operation as part of the public API.

// f64_from_bits exposes this operation as part of the public API.
@[inline]
pub fn (t &Tensor[T]) f64_from_bits[T]() &Tensor[T] {
	return t.map_values(fn [T](x T) T {
		return cast[T](math.f64_from_bits(td(x).u64()))
	})
}

// factorial returns the elementwise factorial of an tensor

// factorial exposes this operation as part of the public API.

// factorial exposes this operation as part of the public API.
@[inline]
pub fn (t &Tensor[T]) factorial[T]() &Tensor[T] {
	return t.map_values(fn [T](x T) T {
		return cast[T](math.factorial(td(x).f64()))
	})
}

// floor returns the elementwise floor of an tensor

// floor exposes this operation as part of the public API.

// floor exposes this operation as part of the public API.
@[inline]
pub fn (t &Tensor[T]) floor[T]() &Tensor[T] {
	return t.map_values(fn [T](x T) T {
		return cast[T](math.floor(td(x).f64()))
	})
}

// fmod returns the fmod elementwise of two tensors

// fmod exposes this operation as part of the public API.

// fmod exposes this operation as part of the public API.
@[inline]
pub fn (a &Tensor[T]) fmod[T](b &Tensor[T]) !&Tensor[T] {
	$if T is $int || T is $float {
		return a.nmap[T]([b], fn [T](xs []T, _ []int) T {
			x := xs[0]
			y := xs[1]
			$if T is $int {
				if y == T(0) {
					return T(0)
				}
				$if T is i8 || T is i16 || T is i32 || T is i64 || T is int {
					if y == T(-1) {
						return T(0)
					}
				}
				return x % y
			} $else {
				return T(math.fmod(f64(x), f64(y)))
			}
		})
	} $else {
		return error('fmod only supports integer and floating-point tensors')
	}
}

// gamma returns the elementwise gamma of an tensor

// gamma exposes this operation as part of the public API.

// gamma exposes this operation as part of the public API.
@[inline]
pub fn (t &Tensor[T]) gamma[T]() &Tensor[T] {
	return t.map_values(fn [T](x T) T {
		return cast[T](math.gamma(td(x).f64()))
	})
}

// gcd returns the gcd elementwise of two tensors

// gcd exposes this operation as part of the public API.

// gcd exposes this operation as part of the public API.
@[inline]
pub fn (a &Tensor[T]) gcd[T](b &Tensor[T]) !&Tensor[T] {
	return a.nmap[T]([b], fn [T](xs []T, _ []int) T {
		x := xs[0]
		y := xs[1]
		return cast[T](math.gcd(td(x).i64(), td(y).i64()))
	})
}

// hypot returns the hypot elementwise of two tensors

// hypot exposes this operation as part of the public API.

// hypot exposes this operation as part of the public API.
@[inline]
pub fn (a &Tensor[T]) hypot[T](b &Tensor[T]) !&Tensor[T] {
	return a.nmap[T]([b], fn [T](xs []T, _ []int) T {
		x := xs[0]
		y := xs[1]
		return cast[T](math.hypot(td(x).f64(), td(y).f64()))
	})
}

// lcm returns the lcm elementwise of two tensors

// lcm exposes this operation as part of the public API.

// lcm exposes this operation as part of the public API.
@[inline]
pub fn (a &Tensor[T]) lcm[T](b &Tensor[T]) !&Tensor[T] {
	return a.nmap[T]([b], fn [T](xs []T, _ []int) T {
		x := xs[0]
		y := xs[1]
		return cast[T](math.lcm(td(x).i64(), td(y).i64()))
	})
}

// log returns the elementwise log of an tensor
// On dense f64/f32 tensors the result comes from the vsl AVX2+FMA array kernel
// (pure-V fallback elsewhere): <= ~1.4 ulp from the true value, so it may differ
// from math.log in the last bits; NaN/Inf/signed zeros match. Strided and other
// dtypes use the generic path.

// log exposes this operation as part of the public API.

// log exposes this operation as part of the public API.
@[inline]
pub fn (t &Tensor[T]) log[T]() &Tensor[T] {
	if out := unary_vmath_dense[T](t, .log) {
		return out
	}
	if t.is_row_major_contiguous() && t.data.data.len == t.size {
		mut ret := tensor_like_overwrite[T](t)
		$if T is f64 {
			for i in 0 .. t.size {
				ret.data.data[i] = math.log(t.data.data[i])
			}
		} $else $if T is f32 {
			for i in 0 .. t.size {
				ret.data.data[i] = f32(math.log(f64(t.data.data[i])))
			}
		} $else {
			for i in 0 .. t.size {
				ret.data.data[i] = cast[T](math.log(td(t.data.data[i]).f64()))
			}
		}
		return ret
	}
	return t.map_values(fn [T](x T) T {
		return cast[T](math.log(td(x).f64()))
	})
}

// log10 returns the elementwise log10 of an tensor

// log10 exposes this operation as part of the public API.

// log10 exposes this operation as part of the public API.
@[inline]
pub fn (t &Tensor[T]) log10[T]() &Tensor[T] {
	if t.is_row_major_contiguous() && t.data.data.len == t.size {
		mut ret := tensor_like[T](t)
		$if T is f64 {
			for i in 0 .. t.size {
				ret.data.data[i] = math.log10(t.data.data[i])
			}
		} $else $if T is f32 {
			for i in 0 .. t.size {
				ret.data.data[i] = f32(math.log10(f64(t.data.data[i])))
			}
		} $else {
			for i in 0 .. t.size {
				ret.data.data[i] = cast[T](math.log10(td(t.data.data[i]).f64()))
			}
		}
		return ret
	}
	return t.map_values(fn [T](x T) T {
		return cast[T](math.log10(td(x).f64()))
	})
}

// log1p returns the elementwise log1p of an tensor
// On dense f64/f32 tensors the result comes from the vsl AVX2+FMA array kernel
// (pure-V fallback elsewhere): <= ~1.4 ulp from the true value, so it may differ
// from math.log1p in the last bits; NaN/Inf/signed zeros match. Strided and other
// dtypes use the generic path.

// log1p exposes this operation as part of the public API.

// log1p exposes this operation as part of the public API.
@[inline]
pub fn (t &Tensor[T]) log1p[T]() &Tensor[T] {
	if out := unary_vmath_dense[T](t, .log1p) {
		return out
	}
	if t.is_row_major_contiguous() && t.data.data.len == t.size {
		mut ret := tensor_like[T](t)
		$if T is f64 {
			for i in 0 .. t.size {
				ret.data.data[i] = math.log1p(t.data.data[i])
			}
		} $else $if T is f32 {
			for i in 0 .. t.size {
				ret.data.data[i] = f32(math.log1p(f64(t.data.data[i])))
			}
		} $else {
			for i in 0 .. t.size {
				ret.data.data[i] = cast[T](math.log1p(td(t.data.data[i]).f64()))
			}
		}
		return ret
	}
	return t.map_values(fn [T](x T) T {
		return cast[T](math.log1p(td(x).f64()))
	})
}

// log2 returns the elementwise log2 of an tensor

// log2 exposes this operation as part of the public API.

// log2 exposes this operation as part of the public API.
@[inline]
pub fn (t &Tensor[T]) log2[T]() &Tensor[T] {
	if t.is_row_major_contiguous() && t.data.data.len == t.size {
		mut ret := tensor_like[T](t)
		$if T is f64 {
			for i in 0 .. t.size {
				ret.data.data[i] = math.log2(t.data.data[i])
			}
		} $else $if T is f32 {
			for i in 0 .. t.size {
				ret.data.data[i] = f32(math.log2(f64(t.data.data[i])))
			}
		} $else {
			for i in 0 .. t.size {
				ret.data.data[i] = cast[T](math.log2(td(t.data.data[i]).f64()))
			}
		}
		return ret
	}
	return t.map_values(fn [T](x T) T {
		return cast[T](math.log2(td(x).f64()))
	})
}

// log_factorial returns the elementwise log_factorial of an tensor

// log_factorial exposes this operation as part of the public API.

// log_factorial exposes this operation as part of the public API.
@[inline]
pub fn (t &Tensor[T]) log_factorial[T]() &Tensor[T] {
	return t.map_values(fn [T](x T) T {
		return cast[T](math.log_factorial(td(x).f64()))
	})
}

// log_gamma returns the elementwise log_gamma of an tensor

// log_gamma exposes this operation as part of the public API.

// log_gamma exposes this operation as part of the public API.
@[inline]
pub fn (t &Tensor[T]) log_gamma[T]() &Tensor[T] {
	return t.map_values(fn [T](x T) T {
		return cast[T](math.log_gamma(td(x).f64()))
	})
}

// log_n returns the log_n elementwise of two tensors

// log_n exposes this operation as part of the public API.

// log_n exposes this operation as part of the public API.
@[inline]
pub fn (a &Tensor[T]) log_n[T](b &Tensor[T]) !&Tensor[T] {
	return a.nmap[T]([b], fn [T](xs []T, _ []int) T {
		x := xs[0]
		y := xs[1]
		return cast[T](math.log_n(td(x).f64(), td(y).f64()))
	})
}

// max returns the elementwise maximum and propagates NaNs, like numpy.maximum.
@[inline]
pub fn (a &Tensor[T]) max[T](b &Tensor[T]) !&Tensor[T] {
	return tensor_extreme[T](a, b, true, false)
}

// min returns the elementwise minimum and propagates NaNs, like numpy.minimum.
@[inline]
pub fn (a &Tensor[T]) min[T](b &Tensor[T]) !&Tensor[T] {
	return tensor_extreme[T](a, b, false, false)
}

// fmax returns the elementwise maximum, ignoring a single NaN operand, like
// numpy.fmax. If both operands are NaN, the left operand is returned.
@[inline]
pub fn (a &Tensor[T]) fmax[T](b &Tensor[T]) !&Tensor[T] {
	return tensor_extreme[T](a, b, true, true)
}

// fmin returns the elementwise minimum, ignoring a single NaN operand, like
// numpy.fmin. If both operands are NaN, the left operand is returned.
@[inline]
pub fn (a &Tensor[T]) fmin[T](b &Tensor[T]) !&Tensor[T] {
	return tensor_extreme[T](a, b, false, true)
}

@[direct_array_access]
fn tensor_extreme[T](a &Tensor[T], b &Tensor[T], want_max bool, ignore_nan bool) !&Tensor[T] {
	$if T is f64 {
		if !ignore_nan && a.shape == b.shape && a.is_row_major_contiguous()
			&& b.is_row_major_contiguous() && a.data.data.len == a.size && b.data.data.len == b.size {
			mut result := empty_uninitialized_float[f64](a.shape, memory: .row_major)
			propagate_extreme_slices[f64](mut result.data.data, a.data.data, b.data.data,
				want_max)
			return result
		}
	}
	$if T is f32 {
		if a.shape == b.shape && a.is_row_major_contiguous()
			&& b.is_row_major_contiguous() && a.data.data.len == a.size && b.data.data.len == b.size {
			mut result := empty_uninitialized_float[f32](a.shape, memory: .row_major)
			if ignore_nan {
				for i in 0 .. a.size {
					result.data.data[i] = numpy_extreme[f32](a.data.data[i], b.data.data[i],
						want_max, ignore_nan)
				}
			} else {
				propagate_extreme_slices[f32](mut result.data.data, a.data.data, b.data.data,
					want_max)
			}
			return result
		}
	}
	if a.shape == b.shape && a.is_row_major_contiguous() && b.is_row_major_contiguous()
		&& a.data.data.len == a.size && b.data.data.len == b.size {
		mut result := empty[T](a.shape, memory: .row_major)
		for i in 0 .. a.size {
			result.data.data[i] = numpy_extreme[T](a.data.data[i], b.data.data[i], want_max,
				ignore_nan)
		}
		return result
	}
	return a.nmap[T]([b], fn [want_max, ignore_nan] [T](xs []T, _ []int) T {
		return numpy_extreme[T](xs[0], xs[1], want_max, ignore_nan)
	})
}

// propagate_extreme_slices writes the NaN-propagating elementwise maximum (or
// minimum) of two equal-length slices. Ties return b, matching numpy_extreme
// without ignore_nan. The NaN case selects x + y, which is NaN whenever either
// operand is, so the loop body is a pair of compares and a blend that the C
// compiler can vectorize instead of a call to is_nan per element.
@[direct_array_access]
fn propagate_extreme_slices[T](mut dst []T, a []T, b []T, want_max bool) {
	n := dst.len
	if want_max {
		for i in 0 .. n {
			x := a[i]
			y := b[i]
			dst[i] = if x > y || x != x { x } else { y }
		}
	} else {
		for i in 0 .. n {
			x := a[i]
			y := b[i]
			dst[i] = if x < y || x != x { x } else { y }
		}
	}
}

@[inline]
fn numpy_extreme[T](a T, b T, want_max bool, ignore_nan bool) T {
	$if T is f32 || T is f64 {
		a_nan := math.is_nan(f64(a))
		b_nan := math.is_nan(f64(b))
		if a_nan || b_nan {
			if ignore_nan {
				if a_nan && b_nan {
					return a
				}
				return if a_nan { b } else { a }
			}
			return if a_nan { a } else { b }
		}
		if ignore_nan && a == T(0) && b == T(0) {
			if want_max {
				return if math.signbit(f64(a)) { b } else { a }
			}
			return if math.signbit(f64(a)) { a } else { b }
		}
		return if want_max {
			if a > b { a } else { b }
		} else {
			if a < b { a } else { b }
		}
	} $else $if T is vcomplex.Complex {
		a_nan := math.is_nan(a.re) || math.is_nan(a.im)
		b_nan := math.is_nan(b.re) || math.is_nan(b.im)
		if a_nan || b_nan {
			if ignore_nan {
				if a_nan && b_nan {
					return a
				}
				return if a_nan { b } else { a }
			}
			return if a_nan { a } else { b }
		}
		if a.re != b.re {
			return if want_max {
				if a.re > b.re { a } else { b }
			} else {
				if a.re < b.re { a } else { b }
			}
		}
		if a.im != b.im {
			return if want_max {
				if a.im > b.im { a } else { b }
			} else {
				if a.im < b.im { a } else { b }
			}
		}
		return a
	} $else $if T is bool {
		return if want_max { a || b } else { a && b }
	} $else $if T is $int {
		return if want_max {
			if a > b { a } else { b }
		} else {
			if a < b { a } else { b }
		}
	} $else $if T is string {
		return if want_max {
			if a > b { a } else { b }
		} else {
			if a < b { a } else { b }
		}
	} $else {
		panic('elementwise extrema do not support ${T.name}')
	}
}

// nextafter returns the nextafter elementwise of two tensors

// nextafter exposes this operation as part of the public API.

// nextafter exposes this operation as part of the public API.
@[inline]
pub fn (a &Tensor[T]) nextafter[T](b &Tensor[T]) !&Tensor[T] {
	return a.nmap[T]([b], fn [T](xs []T, _ []int) T {
		x := xs[0]
		y := xs[1]
		return cast[T](math.nextafter(td(x).f64(), td(y).f64()))
	})
}

// nextafter32 returns the nextafter32 elementwise of two tensors

// nextafter32 exposes this operation as part of the public API.

// nextafter32 exposes this operation as part of the public API.
@[inline]
pub fn (a &Tensor[T]) nextafter32[T](b &Tensor[T]) !&Tensor[T] {
	return a.nmap[T]([b], fn [T](xs []T, _ []int) T {
		x := xs[0]
		y := xs[1]
		return cast[T](math.nextafter32(td(x).f32(), td(y).f32()))
	})
}

// pow returns the pow elementwise of two tensors

// pow exposes this operation as part of the public API.

// pow exposes this operation as part of the public API.
@[inline]
pub fn (a &Tensor[T]) pow[T](b &Tensor[T]) !&Tensor[T] {
	return a.nmap[T]([b], fn [T](xs []T, _ []int) T {
		$if T is vcomplex.Complex {
			return complex_power_value(xs[0], xs[1])
		} $else {
			x := xs[0]
			y := xs[1]
			return cast[T](math.pow(td(x).f64(), td(y).f64()))
		}
	})
}

// square returns the elementwise square while preserving the tensor dtype.
pub fn (t &Tensor[T]) square[T]() !&Tensor[T] {
	$if T is bool {
		return t.map_values(fn [T](value T) T {
			return square_value[T](value)
		})
	} $else $if T is $int || T is $float || T is vcomplex.Complex {
		return t.map_values(fn [T](value T) T {
			return square_value[T](value)
		})
	} $else {
		return error('square supports only numeric and boolean tensors')
	}
}

// square_into writes the elementwise square to a same-shaped output tensor.
// Internally overlapping or ambiguous output layouts are rejected. Overlapping
// input and output storage is safe; input values are snapshotted before writes.
pub fn (t &Tensor[T]) square_into[T](mut out Tensor[T]) !&Tensor[T] {
	if out.shape != t.shape {
		return error('square_into output shape ${out.shape} must match input shape ${t.shape}')
	}
	if tensor_has_possible_internal_overlap[T](&out) {
		return error('square_into output must have a provably non-overlapping stride layout')
	}
	$if T is bool {
		return square_values_into[T](t, mut out)
	} $else $if T is $int || T is $float || T is vcomplex.Complex {
		return square_values_into[T](t, mut out)
	} $else {
		return error('square_into supports only numeric and boolean tensors')
	}
}

fn tensor_has_possible_internal_overlap[T](t &Tensor[T]) bool {
	if t.size <= 1 {
		return false
	}
	if t.shape.len != t.strides.len {
		return true
	}
	mut axes := []int{}
	min_int := -max_int - 1
	for axis, dimension in t.shape {
		if dimension <= 1 {
			continue
		}
		stride := t.strides[axis]
		if stride <= 0 || stride == min_int {
			return true
		}
		axes << axis
	}
	for i in 1 .. axes.len {
		axis := axes[i]
		stride := if t.strides[axis] < 0 { -t.strides[axis] } else { t.strides[axis] }
		mut position := i
		for position > 0 {
			previous_axis := axes[position - 1]
			previous_stride := if t.strides[previous_axis] < 0 {
				-t.strides[previous_axis]
			} else {
				t.strides[previous_axis]
			}
			if previous_stride <= stride {
				break
			}
			axes[position] = previous_axis
			position--
		}
		axes[position] = axis
	}
	mut max_offset := 0
	for axis in axes {
		raw_stride := t.strides[axis]
		stride := if raw_stride < 0 { -raw_stride } else { raw_stride }
		if stride <= max_offset {
			return true
		}
		span := t.shape[axis] - 1
		if span > 0 && stride > (max_int - max_offset) / span {
			return true
		}
		max_offset += span * stride
	}
	return false
}

fn square_values_into[T](t &Tensor[T], mut out Tensor[T]) &Tensor[T] {
	overlaps := tensor_shares_storage[T, T](t, &out)
	mut source_values := []T{}
	if overlaps {
		source_values = t.to_array()
	}
	if !overlaps && t.is_row_major_contiguous() && out.is_row_major_contiguous()
		&& t.data.data.len == t.size && out.data.data.len == out.size {
		for i in 0 .. t.size {
			out.data.data[i] = square_value[T](t.data.data[i])
		}
		return out
	}
	for i in 0 .. t.size {
		value := if overlaps { source_values[i] } else { t.get_nth(i) }
		out.set_nth[T](i, square_value[T](value))
	}
	return out
}

fn square_value[T](value T) T {
	$if T is bool {
		return value
	} $else $if T is $int || T is $float || T is vcomplex.Complex {
		return value * value
	} $else {
		return value
	}
}

// pow10 returns the elementwise pow10 of an tensor

// pow10 exposes this operation as part of the public API.

// pow10 exposes this operation as part of the public API.
@[inline]
pub fn (t &Tensor[T]) pow10[T]() &Tensor[T] {
	return t.map_values(fn [T](x T) T {
		return cast[T](math.pow10(td(x).int()))
	})
}

// radians returns the elementwise deg2rad of an tensor

// radians exposes this operation as part of the public API.

// radians exposes this operation as part of the public API.
@[inline]
pub fn (t &Tensor[T]) radians[T]() &Tensor[T] {
	return t.map_values(fn [T](x T) T {
		return cast[T](math.radians(td(x).f64()))
	})
}

// round rounds elements of an tensor elementwise

// round exposes this operation as part of the public API.

// round exposes this operation as part of the public API.
@[inline]
pub fn (t &Tensor[T]) round[T]() &Tensor[T] {
	return t.map_values(fn [T](x T) T {
		return cast[T](math.round(td(x).f64()))
	})
}

// round_to_even round_to_evens elements of an tensor elementwise

// round_to_even exposes this operation as part of the public API.

// round_to_even exposes this operation as part of the public API.
@[inline]
pub fn (t &Tensor[T]) round_to_even[T]() &Tensor[T] {
	return t.map_values(fn [T](x T) T {
		return cast[T](math.round_to_even(td(x).f64()))
	})
}

// round_decimals rounds real floating-point elements to a decimal position,
// following NumPy's ties-to-even rule. Negative decimals round to tens,
// hundreds, and larger place values. Integer tensors are copied unchanged.
pub fn (t &Tensor[T]) round_decimals[T](decimals int) &Tensor[T] {
	$if T is f32 || T is f64 {
		scale := math.pow(10.0, math.abs(f64(decimals)))
		return t.map_values(fn [decimals, scale] [T](value T) T {
			value_f64 := f64(value)
			if math.is_nan(value_f64) || math.is_inf(value_f64, 0) {
				return value
			}
			if math.is_inf(scale, 0) {
				return if decimals > 0 { value } else { cast[T](0.0) }
			}
			if decimals > 0 {
				scaled := value_f64 * scale
				if math.is_inf(scaled, 0) {
					return value
				}
				return cast[T](math.round_to_even(scaled) / scale)
			}
			return cast[T](math.round_to_even(value_f64 / scale) * scale)
		})
	} $else {
		return t.copy(.row_major)
	}
}

// sin returns the elementwise sin of an tensor

// sin exposes this operation as part of the public API.

// sin exposes this operation as part of the public API.
@[inline]
pub fn (t &Tensor[T]) sin[T]() &Tensor[T] {
	if t.is_row_major_contiguous() && t.data.data.len == t.size {
		mut ret := tensor_like[T](t)
		$if T is f64 {
			for i in 0 .. t.size {
				ret.data.data[i] = math.sin(t.data.data[i])
			}
		} $else $if T is f32 {
			for i in 0 .. t.size {
				ret.data.data[i] = f32(math.sin(f64(t.data.data[i])))
			}
		} $else {
			for i in 0 .. t.size {
				ret.data.data[i] = cast[T](math.sin(td(t.data.data[i]).f64()))
			}
		}
		return ret
	}
	return t.map_values(fn [T](x T) T {
		return cast[T](math.sin(td(x).f64()))
	})
}

// sinc returns sin(pi*x)/(pi*x) elementwise, with a value of 1 at either
// signed zero. Only f32 and f64 tensors are supported; the input dtype and
// shape are preserved.
pub fn (t &Tensor[T]) sinc[T]() !&Tensor[T] {
	$if T is f32 || T is f64 {
		mut result := empty[T](t.shape.clone(), memory: .row_major)
		for flat_index in 0 .. t.size {
			value := f64(t.get_nth(flat_index))
			if value == 0.0 {
				result.data.data[flat_index] = T(1.0)
				continue
			}
			if math.is_nan(value) || math.is_inf(value, 1) || math.is_inf(value, -1) {
				result.data.data[flat_index] = T(math.nan())
				continue
			}
			pi_x := math.pi * value
			result.data.data[flat_index] = T(math.sin(pi_x) / pi_x)
		}
		return result
	} $else {
		return error('sinc requires an f32 or f64 tensor')
	}
}

// sinh returns the elementwise sinh of an tensor

// sinh exposes this operation as part of the public API.

// sinh exposes this operation as part of the public API.
@[inline]
pub fn (t &Tensor[T]) sinh[T]() &Tensor[T] {
	if t.is_row_major_contiguous() && t.data.data.len == t.size {
		mut ret := tensor_like[T](t)
		$if T is f64 {
			for i in 0 .. t.size {
				ret.data.data[i] = math.sinh(t.data.data[i])
			}
		} $else $if T is f32 {
			for i in 0 .. t.size {
				ret.data.data[i] = f32(math.sinh(f64(t.data.data[i])))
			}
		} $else {
			for i in 0 .. t.size {
				ret.data.data[i] = cast[T](math.sinh(td(t.data.data[i]).f64()))
			}
		}
		return ret
	}
	return t.map_values(fn [T](x T) T {
		return cast[T](math.sinh(td(x).f64()))
	})
}

// sqrt returns the elementwise square root of an tensor

// sqrt exposes this operation as part of the public API.

// sqrt exposes this operation as part of the public API.
@[inline]
pub fn (t &Tensor[T]) sqrt[T]() &Tensor[T] {
	if t.is_row_major_contiguous() && t.data.data.len == t.size {
		mut ret := tensor_like_overwrite[T](t)
		$if T is f64 {
			for i in 0 .. t.size {
				ret.data.data[i] = math.sqrt(t.data.data[i])
			}
		} $else $if T is f32 {
			for i in 0 .. t.size {
				ret.data.data[i] = f32(math.sqrt(f64(t.data.data[i])))
			}
		} $else {
			for i in 0 .. t.size {
				ret.data.data[i] = cast[T](math.sqrt(td(t.data.data[i]).f64()))
			}
		}
		return ret
	}
	return t.map_values(fn [T](x T) T {
		return cast[T](math.sqrt(td(x).f64()))
	})
}

// reciprocal returns the elementwise floating-point reciprocal.
pub fn (t &Tensor[T]) reciprocal[T]() !&Tensor[T] {
	$if T is f32 || T is f64 {
		mut result := empty[T](t.shape.clone(), memory: .row_major)
		for flat_index in 0 .. t.size {
			result.data.data[flat_index] = T(1.0 / f64(t.get_nth(flat_index)))
		}
		return result
	} $else {
		return error('reciprocal requires an f32 or f64 tensor')
	}
}

// tan returns the elementwise tan of an tensor

// tan exposes this operation as part of the public API.

// tan exposes this operation as part of the public API.
@[inline]
pub fn (t &Tensor[T]) tan[T]() &Tensor[T] {
	if t.is_row_major_contiguous() && t.data.data.len == t.size {
		mut ret := tensor_like[T](t)
		$if T is f64 {
			for i in 0 .. t.size {
				ret.data.data[i] = math.tan(t.data.data[i])
			}
		} $else $if T is f32 {
			for i in 0 .. t.size {
				ret.data.data[i] = f32(math.tan(f64(t.data.data[i])))
			}
		} $else {
			for i in 0 .. t.size {
				ret.data.data[i] = cast[T](math.tan(td(t.data.data[i]).f64()))
			}
		}
		return ret
	}
	return t.map_values(fn [T](x T) T {
		return cast[T](math.tan(td(x).f64()))
	})
}

// tanh returns the elementwise tanh of an tensor
// On dense f64/f32 tensors the result comes from the vsl AVX2+FMA array kernel
// (pure-V fallback elsewhere): <= ~1.4 ulp from the true value, so it may differ
// from math.tanh in the last bits; NaN/Inf/signed zeros match. Strided and other
// dtypes use the generic path.

// tanh exposes this operation as part of the public API.

// tanh exposes this operation as part of the public API.
@[inline]
pub fn (t &Tensor[T]) tanh[T]() &Tensor[T] {
	if out := unary_vmath_dense[T](t, .tanh) {
		return out
	}
	if t.is_row_major_contiguous() && t.data.data.len == t.size {
		mut ret := tensor_like_overwrite[T](t)
		$if T is f64 {
			for i in 0 .. t.size {
				ret.data.data[i] = math.tanh(t.data.data[i])
			}
		} $else $if T is f32 {
			for i in 0 .. t.size {
				ret.data.data[i] = f32(math.tanh(f64(t.data.data[i])))
			}
		} $else {
			for i in 0 .. t.size {
				ret.data.data[i] = cast[T](math.tanh(td(t.data.data[i]).f64()))
			}
		}
		return ret
	}
	return t.map_values(fn [T](x T) T {
		return cast[T](math.tanh(td(x).f64()))
	})
}

// sigmoid returns the elementwise logistic function 1 / (1 + exp(-x)). Dense
// f64 and f32 tensors use the vectorized vsl kernel (<= ~1.4 ulp vs math.*);
// every other layout or dtype evaluates the formula in f64 per element.
pub fn (t &Tensor[T]) sigmoid[T]() &Tensor[T] {
	if out := unary_vmath_dense[T](t, .sigmoid) {
		return out
	}
	return t.map_values(fn [T](x T) T {
		return cast[T](1.0 / (1.0 + math.exp(-td(x).f64())))
	})
}

// trunc returns the elementwise trunc of an tensor

// trunc exposes this operation as part of the public API.

// trunc exposes this operation as part of the public API.
@[inline]
pub fn (t &Tensor[T]) trunc[T]() &Tensor[T] {
	return t.map_values(fn [T](x T) T {
		return cast[T](math.trunc(td(x).f64()))
	})
}

// interp performs one-dimensional linear interpolation. For each value in `x`,
// it returns the corresponding interpolated value from `fp` indexed by `xp`,
// matching NumPy's `numpy.interp` for monotonically increasing `xp`. Values
// outside the `xp` range use the first or last `fp` value unless `left` or
// `right` are provided.
pub fn interp(x &Tensor[f64], xp &Tensor[f64], fp &Tensor[f64], left ?f64,
	right ?f64) !&Tensor[f64] {
	if xp.rank() != 1 || fp.rank() != 1 {
		return error('interp: xp and fp must be one-dimensional')
	}
	if xp.size() != fp.size() {
		return error('interp: xp and fp must have the same length')
	}
	if xp.size() == 0 {
		return error('interp: xp and fp must not be empty')
	}
	mut left_value := fp.get_nth(0)
	if v := left {
		left_value = v
	}
	mut right_value := fp.get_nth(fp.size() - 1)
	if v := right {
		right_value = v
	}
	mut result := []f64{len: x.size}
	for i in 0 .. x.size {
		value := x.get_nth(i)
		if value < xp.get_nth(0) {
			result[i] = left_value
			continue
		}
		if value > xp.get_nth(xp.size() - 1) {
			result[i] = right_value
			continue
		}
		// Exact match on the last sample returns that sample's value, matching
		// NumPy, rather than applying the right override or an interval.
		if value == xp.get_nth(xp.size() - 1) {
			result[i] = fp.get_nth(fp.size() - 1)
			continue
		}
		// binary search for the interval
		mut lo := 0
		mut hi := xp.size() - 1
		for hi - lo > 1 {
			mid := (lo + hi) / 2
			if value < xp.get_nth(mid) {
				hi = mid
			} else {
				lo = mid
			}
		}
		x0 := xp.get_nth(lo)
		y0 := fp.get_nth(lo)
		if value == x0 {
			result[i] = y0
			continue
		}
		x1 := xp.get_nth(hi)
		y1 := fp.get_nth(hi)
		// Equal bracketing samples return y0 instead of forming (inf-inf)/(x1-x0).
		if y0 == y1 {
			result[i] = y0
			continue
		}
		if x1 - x0 == 0 {
			result[i] = y0
		} else {
			slope := (y1 - y0) / (x1 - x0)
			result[i] = y0 + (value - x0) * slope
		}
	}
	return from_array[f64](result, x.shape)
}

// convolve computes the one-dimensional convolution of two tensors, matching
// NumPy's `numpy.convolve`. The `mode` argument selects `full`, `same`, or
// `valid` output, following NumPy semantics.
pub fn convolve(a &Tensor[f64], v &Tensor[f64], mode string) !&Tensor[f64] {
	if a.rank() != 1 || v.rank() != 1 {
		return error('convolve: inputs must be one-dimensional')
	}
	if mode != 'full' && mode != 'same' && mode != 'valid' {
		return error("convolve: mode must be 'full', 'same', or 'valid'")
	}
	aa, vv := if a.size() < v.size() { v, a } else { a, v }
	la := aa.size()
	lv := vv.size()
	// full convolution length
	full_len := la + lv - 1
	mut full_result := []f64{len: full_len}
	for n in 0 .. full_len {
		mut acc := 0.0
		// k such that 0 <= k < la and 0 <= n-k < lv  => k in [n-lv+1, n]
		mut k_start := n - lv + 1
		if k_start < 0 {
			k_start = 0
		}
		mut k_end := n
		if k_end >= la {
			k_end = la - 1
		}
		for k := k_start; k <= k_end; k++ {
			acc += aa.get_nth(k) * vv.get_nth(n - k)
		}
		full_result[n] = acc
	}
	if mode == 'full' {
		return from_array[f64](full_result, [full_len])
	}
	if mode == 'valid' {
		out_len := la - lv + 1
		if out_len <= 0 {
			return from_array[f64]([]f64{}, [0])
		}
		start := lv - 1
		mut valid := []f64{len: out_len}
		for i in 0 .. out_len {
			valid[i] = full_result[start + i]
		}
		return from_array[f64](valid, [out_len])
	}
	// same: center, length = max(la, lv)
	out_len := if la >= lv { la } else { lv }
	mut same := []f64{len: out_len}
	// offset to center
	offset := (lv - 1) / 2
	for i in 0 .. out_len {
		idx := i + offset
		if idx >= 0 && idx < full_len {
			same[i] = full_result[idx]
		} else {
			same[i] = 0.0
		}
	}
	return from_array[f64](same, [out_len])
}

// unwrap removes discontinuities from a phase tensor by adding multiples of
// `period` (default 2*pi) so that consecutive differences stay within
// `discont` (default pi), matching NumPy's `numpy.unwrap`. The unwrap is
// performed along `axis` (default -1).
pub fn unwrap(p &Tensor[f64], discont ?f64, period ?f64, axis ?int) !&Tensor[f64] {
	mut d := math.pi
	if v := discont {
		d = v
	}
	mut per := 2.0 * math.pi
	if v := period {
		per = v
	}
	mut ax := -1
	if v := axis {
		ax = v
	}
	rank := p.rank()
	if rank == 0 {
		return from_array[f64](p.to_array(), p.shape)
	}
	ax = if ax < 0 { ax + rank } else { ax }
	if ax < 0 || ax >= rank {
		return error('unwrap: axis out of bounds')
	}
	// Move axis to last if needed.
	mut perm := []int{}
	mut need_permute := ax != rank - 1
	if need_permute {
		for i in 0 .. rank {
			if i != ax {
				perm << i
			}
		}
		perm << ax
	}
	work := if need_permute { p.transpose(perm)! } else { p }
	result := unwrap_last_axis(work, d, per)!
	if need_permute {
		// inverse permutation
		mut inv := []int{len: rank}
		for i in 0 .. rank {
			inv[perm[i]] = i
		}
		return result.transpose(inv)!
	}
	return result
}

fn unwrap_last_axis(p &Tensor[f64], discont f64, period f64) !&Tensor[f64] {
	shape := p.shape.clone()
	rank := shape.len
	axis_len := shape[rank - 1]
	if axis_len <= 1 {
		return from_array[f64](p.to_array(), shape)
	}
	mut prefix := 1
	for i in 0 .. rank - 1 {
		prefix *= shape[i]
	}
	if prefix == 0 {
		prefix = 1
	}
	orig := p.to_array()
	mut data := orig.clone()
	for line in 0 .. prefix {
		base := line * axis_len
		mut dd := []f64{len: axis_len - 1}
		for i in 0 .. axis_len - 1 {
			dd[i] = orig[base + i + 1] - orig[base + i]
		}
		mut ph := []f64{len: axis_len - 1}
		for i in 0 .. axis_len - 1 {
			d := dd[i]
			mut ddmod := math.mod(d + discont, period) - discont
			if ddmod == -discont && d > 0 {
				ddmod = discont
			}
			ph[i] = ddmod - d
			if math.abs(d) < discont {
				ph[i] = 0
			}
		}
		mut cum := 0.0
		for i in 0 .. axis_len - 1 {
			cum += ph[i]
			data[base + i + 1] = orig[base + i + 1] + cum
		}
	}
	return from_array[f64](data, shape)
}

// correlate computes the one-dimensional cross-correlation of two tensors,
// matching NumPy's `numpy.correlate`. It is equivalent to convolving the first
// input with the reversed second input.
pub fn correlate(a &Tensor[f64], v &Tensor[f64], mode string) !&Tensor[f64] {
	if a.rank() != 1 || v.rank() != 1 {
		return error('correlate: inputs must be one-dimensional')
	}
	la := a.size()
	lv := v.size()
	if la == 0 || lv == 0 {
		return error('correlate: operands must not be empty')
	}
	if mode != 'full' && mode != 'same' && mode != 'valid' {
		return error("correlate: mode must be 'full', 'same', or 'valid'")
	}

	// NumPy's 'valid' window spans every fully overlapping lag, while 'same'
	// is centred on the full correlation with length max(la, lv).
	mut first_lag := 0
	mut out_len := la + lv - 1
	if mode == 'valid' {
		first_lag = if la < lv { la - 1 } else { lv - 1 }
		out_len = if la < lv { lv - la + 1 } else { la - lv + 1 }
	} else if mode == 'same' {
		out_len = if la < lv { lv } else { la }
		first_lag = if la < lv { la / 2 } else { (lv - 1) / 2 }
	}

	a_values := a.flatten()!.to_array()
	v_values := v.flatten()!.to_array()
	mut rv := []f64{len: lv}
	for i, value in v_values {
		rv[lv - 1 - i] = value
	}

	mut result := []f64{len: out_len}
	for j in 0 .. out_len {
		lag := first_lag + j
		k_start := if lag - lv + 1 > 0 { lag - lv + 1 } else { 0 }
		k_end := if lag < la - 1 { lag } else { la - 1 }
		mut acc := 0.0
		for k := k_start; k <= k_end; k++ {
			acc += a_values[k] * rv[lag - k]
		}
		result[j] = acc
	}
	return from_array[f64](result, [out_len])
}

// isposinf reports which elements are positive infinity, matching NumPy's
// `numpy.isposinf`.
pub fn isposinf[T](t &Tensor[T]) !&Tensor[bool] {
	return map_inf_sign[T](t, true)
}

// isneginf reports which elements are negative infinity, matching NumPy's
// `numpy.isneginf`.
pub fn isneginf[T](t &Tensor[T]) !&Tensor[bool] {
	return map_inf_sign[T](t, false)
}

fn map_inf_sign[T](t &Tensor[T], positive bool) !&Tensor[bool] {
	mut result := []bool{len: t.size}
	for i in 0 .. t.size {
		value := f64(t.get_nth(i))
		if math.is_inf(value, 0) {
			result[i] = if positive { value > 0 } else { value < 0 }
		}
	}
	return from_array[bool](result, t.shape)
}

// cumulative_trapezoid returns the cumulative trapezoidal integral of `y`
// along its last axis, with a leading zero so the result has the same shape as
// the input. This matches NumPy's `numpy.cumulative_trapezoid` with
// `initial=0` and uniform spacing `dx`.
pub fn cumulative_trapezoid(y &Tensor[f64], dx ?f64) !&Tensor[f64] {
	mut spacing := 1.0
	if v := dx {
		spacing = v
	}
	flat := y.flatten()!.to_array()
	mut result := []f64{len: flat.len}
	if flat.len == 0 {
		return from_array[f64](result, y.shape)
	}
	result[0] = 0.0
	for i in 1 .. flat.len {
		result[i] = result[i - 1] + (flat[i] + flat[i - 1]) * 0.5 * spacing
	}
	return from_array[f64](result, y.shape)
}

// rint rounds each element to the nearest integer, using ties-to-even,
// matching NumPy's `numpy.rint`. The result keeps the input dtype.
pub fn rint[T](t &Tensor[T]) &Tensor[T] {
	return t.round_to_even()
}

// fix rounds each element toward zero to the nearest integer, matching
// NumPy's `numpy.fix`. The result keeps the input dtype.
pub fn fix[T](t &Tensor[T]) &Tensor[T] {
	return t.trunc()
}

// spacing returns the distance from each value to the next representable
// floating-point value, matching NumPy's `numpy.spacing` for f64 tensors.
pub fn spacing(t &Tensor[f64]) !&Tensor[f64] {
	mut result := []f64{len: t.size}
	for i in 0 .. t.size {
		value := t.get_nth(i)
		result[i] = if value < 0.0 {
			value - math.nextafter(value, math.inf(-1))
		} else {
			math.nextafter(value, math.inf(1)) - value
		}
	}
	return from_array[f64](result, t.shape)
}
