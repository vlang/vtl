module vtl

import vsl.float.float32 as vsl_f32
import vsl.float.float64 as vsl_f64

// FastArith selects the arithmetic operator of the contiguous fast-path loops
// below. The operator is resolved outside the loops so every loop body is a
// single inlined operation instead of a closure call per element.
enum FastArith {
	add
	subtract
	multiply
	divide
}

// is_dense_linear reports whether the tensor's storage is exactly its row-major
// elements, so the data slice can be indexed linearly.
@[inline]
fn is_dense_linear[T](t &Tensor[T]) bool {
	return t.is_row_major_contiguous() && t.data.data.len == t.size
}

// arith_scalar_slices writes dst[i] = src[i] op s for the whole slice.
@[direct_array_access]
fn arith_scalar_slices[T](mut dst []T, src []T, s T, op FastArith) {
	n := dst.len
	match op {
		.add {
			for i in 0 .. n {
				dst[i] = src[i] + s
			}
		}
		.subtract {
			for i in 0 .. n {
				dst[i] = src[i] - s
			}
		}
		.multiply {
			for i in 0 .. n {
				dst[i] = src[i] * s
			}
		}
		.divide {
			for i in 0 .. n {
				dst[i] = src[i] / s
			}
		}
	}
}

// arith_promoted_slices writes dst[i] = x op y with operands cast to R. A
// *_scalar flag makes that operand a single value read from index 0. At most
// one operand may be a scalar.
@[direct_array_access]
fn arith_promoted_slices[R, T, U](mut dst []R, a []T, a_scalar bool, b []U, b_scalar bool, op FastArith) {
	n := dst.len
	if b_scalar {
		y := cast_promoted_value[U, R](b[0])
		match op {
			.add {
				for i in 0 .. n {
					dst[i] = cast_promoted_value[T, R](a[i]) + y
				}
			}
			.subtract {
				for i in 0 .. n {
					dst[i] = cast_promoted_value[T, R](a[i]) - y
				}
			}
			.multiply {
				for i in 0 .. n {
					dst[i] = cast_promoted_value[T, R](a[i]) * y
				}
			}
			.divide {
				for i in 0 .. n {
					dst[i] = cast_promoted_value[T, R](a[i]) / y
				}
			}
		}
	} else if a_scalar {
		x := cast_promoted_value[T, R](a[0])
		match op {
			.add {
				for i in 0 .. n {
					dst[i] = x + cast_promoted_value[U, R](b[i])
				}
			}
			.subtract {
				for i in 0 .. n {
					dst[i] = x - cast_promoted_value[U, R](b[i])
				}
			}
			.multiply {
				for i in 0 .. n {
					dst[i] = x * cast_promoted_value[U, R](b[i])
				}
			}
			.divide {
				for i in 0 .. n {
					dst[i] = x / cast_promoted_value[U, R](b[i])
				}
			}
		}
	} else {
		match op {
			.add {
				for i in 0 .. n {
					dst[i] = cast_promoted_value[T, R](a[i]) + cast_promoted_value[U, R](b[i])
				}
			}
			.subtract {
				for i in 0 .. n {
					dst[i] = cast_promoted_value[T, R](a[i]) - cast_promoted_value[U, R](b[i])
				}
			}
			.multiply {
				for i in 0 .. n {
					dst[i] = cast_promoted_value[T, R](a[i]) * cast_promoted_value[U, R](b[i])
				}
			}
			.divide {
				for i in 0 .. n {
					dst[i] = cast_promoted_value[T, R](a[i]) / cast_promoted_value[U, R](b[i])
				}
			}
		}
	}
}

// extrema_promoted_slices writes the NumPy maximum (want_max) or minimum of
// two dense slices cast to R. NaNs propagate with the generic path's operand
// order: a NaN left operand wins, otherwise a NaN right operand is returned
// because the comparison is false.
@[direct_array_access]
fn extrema_promoted_slices[R, T, U](mut dst []R, a []T, b []U, want_max bool) {
	n := dst.len
	if want_max {
		for i in 0 .. n {
			x := cast_promoted_value[T, R](a[i])
			y := cast_promoted_value[U, R](b[i])
			dst[i] = if x > y || x != x { x } else { y }
		}
	} else {
		for i in 0 .. n {
			x := cast_promoted_value[T, R](a[i])
			y := cast_promoted_value[U, R](b[i])
			dst[i] = if x < y || x != x { x } else { y }
		}
	}
}

// unary_f64_slices applies a real unary ufunc to a dense slice, computing in
// f64 and storing as R. It is the contiguous fast path of
// unary_real_ufunc_promoted.
@[direct_array_access]
fn unary_ufunc_slices[R, T](mut dst []R, src []T, operation fn (f64) f64) {
	n := dst.len
	for i in 0 .. n {
		dst[i] = R(operation(f64(src[i])))
	}
}

// tensor_like_overwrite_shape returns a row-major numeric tensor of the given
// shape whose elements the caller overwrites before use. Floats skip the zero
// fill; integers are zero-filled.
fn tensor_like_overwrite_shape[R](shape []int) &Tensor[R] {
	$if R is $float {
		return empty_uninitialized_float[R](shape, memory: .row_major)
	} $else {
		return empty[R](shape, memory: .row_major)
	}
}

// VMathOp selects one of the vsl vectorized array kernels (AVX2+FMA with a
// pure-V fallback) used by the contiguous f64/f32 unary fast paths.
enum VMathOp {
	exp
	expm1
	log
	log1p
	tanh
	sigmoid
}

// vmath_slices runs the vsl array kernel for op over dense slices and reports
// whether it applied. Only f64 and f32 are supported; any other T returns false
// and leaves dst untouched so the caller keeps its generic path. The kernels
// match math.* to <= ~1.4 ulp with identical NaN/Inf/signed-zero handling.
@[inline]
fn vmath_slices[T](op VMathOp, mut dst []T, src []T) bool {
	$if T is f64 {
		mut d := unsafe { *(&[]f64(voidptr(&dst))) }
		s := unsafe { *(&[]f64(voidptr(&src))) }
		match op {
			.exp { vsl_f64.exp_unitary_to(mut d, s) }
			.expm1 { vsl_f64.expm1_unitary_to(mut d, s) }
			.log { vsl_f64.log_unitary_to(mut d, s) }
			.log1p { vsl_f64.log1p_unitary_to(mut d, s) }
			.tanh { vsl_f64.tanh_unitary_to(mut d, s) }
			.sigmoid { vsl_f64.sigmoid_unitary_to(mut d, s) }
		}
		return true
	} $else $if T is f32 {
		mut d := unsafe { *(&[]f32(voidptr(&dst))) }
		s := unsafe { *(&[]f32(voidptr(&src))) }
		match op {
			.exp { vsl_f32.exp_unitary_to(mut d, s) }
			.expm1 { vsl_f32.expm1_unitary_to(mut d, s) }
			.log { vsl_f32.log_unitary_to(mut d, s) }
			.log1p { vsl_f32.log1p_unitary_to(mut d, s) }
			.tanh { vsl_f32.tanh_unitary_to(mut d, s) }
			.sigmoid { vsl_f32.sigmoid_unitary_to(mut d, s) }
		}
		return true
	}
	return false
}

// unary_vmath_dense applies op to a dense f64/f32 tensor through the vsl
// kernels. It returns none for other dtypes or non-dense layouts.
fn unary_vmath_dense[T](t &Tensor[T], op VMathOp) ?&Tensor[T] {
	$if T is f64 || T is f32 {
		if is_dense_linear(t) {
			mut ret := tensor_like_overwrite[T](t)
			if vmath_slices[T](op, mut ret.data.data, t.data.data) {
				return ret
			}
		}
	}
	return none
}

// unary_vmath_promoted is the promoted-ufunc variant: it applies only when the
// input and result dtype are the same f64 or f32 and the input is dense.
fn unary_vmath_promoted[R, T](t &Tensor[T], op VMathOp) ?&Tensor[R] {
	$if T is f64 && R is f64 {
		if is_dense_linear(t) {
			mut result := empty_uninitialized_float[R](t.shape, memory: .row_major)
			if vmath_slices[R](op, mut result.data.data, unsafe { *(&[]R(voidptr(&t.data.data))) }) {
				return result
			}
		}
	} $else $if T is f32 && R is f32 {
		if is_dense_linear(t) {
			mut result := empty_uninitialized_float[R](t.shape, memory: .row_major)
			if vmath_slices[R](op, mut result.data.data, unsafe { *(&[]R(voidptr(&t.data.data))) }) {
				return result
			}
		}
	}
	return none
}
