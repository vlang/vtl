module stats

import vsl.float.float32 as vsl_f32
import vsl.float.float64 as vsl_f64

// Dense f64/f32 reductions routed through the vsl AVX2 kernels (pure-V
// fallback inside vsl off AVX2). Every helper returns ok=false for other
// dtypes and for slices shorter than reduce_fast_min_len, where the kernel
// call overhead outweighs the gain, so callers keep their generic loops.
//
// Semantics are chosen to match the generic loops exactly: the first NaN wins
// (arg extrema), ties keep the lowest index, and the extremum value is read
// back at the argmin/argmax index so signed zeros resolve to the first
// occurrence exactly as the scalar `<` / `>` loops do.
const reduce_fast_min_len = 32

// fast_arg_extreme returns the index of the first minimum (or maximum), or of
// the first NaN, of a non-empty slice.
@[inline]
fn fast_arg_extreme[T](values []T, maximum bool) (int, bool) {
	if values.len < reduce_fast_min_len {
		return 0, false
	}
	$if T is f64 {
		v := unsafe { *(&[]f64(voidptr(&values))) }
		return if maximum { vsl_f64.argmax_unitary(v) } else { vsl_f64.argmin_unitary(v) }, true
	} $else $if T is f32 {
		v := unsafe { *(&[]f32(voidptr(&values))) }
		return if maximum { vsl_f32.argmax_unitary(v) } else { vsl_f32.argmin_unitary(v) }, true
	} $else {
		return 0, false
	}
}

@[inline]
fn fast_minmax_f64(values []f64) (f64, f64) {
	return vsl_f64.minmax_unitary(values)
}

@[inline]
fn fast_minmax_f32(values []f32) (f32, f32) {
	return vsl_f32.minmax_unitary(values)
}

// fast_minmax returns the minimum and maximum of a non-empty slice; any NaN
// makes both NaN. Signed zeros follow vsl (-0 min, +0 max), which only matters
// to callers that subtract the two (ptp), where the result is identical.
@[inline]
fn fast_minmax[T](values []T) (T, T, bool) {
	if values.len < reduce_fast_min_len {
		return T{}, T{}, false
	}
	$if T is f64 {
		v := unsafe { *(&[]f64(voidptr(&values))) }
		mn, mx := fast_minmax_f64(v)
		return T(mn), T(mx), true
	} $else $if T is f32 {
		v := unsafe { *(&[]f32(voidptr(&values))) }
		mn, mx := fast_minmax_f32(v)
		return T(mn), T(mx), true
	} $else {
		return T{}, T{}, false
	}
}

// fast_sum returns the pairwise sum of the slice in the element type.
@[inline]
fn fast_sum[T](values []T) (T, bool) {
	if values.len < reduce_fast_min_len {
		return T{}, false
	}
	$if T is f64 {
		v := unsafe { *(&[]f64(voidptr(&values))) }
		return T(vsl_f64.sum_unitary(v)), true
	} $else $if T is f32 {
		v := unsafe { *(&[]f32(voidptr(&values))) }
		return T(vsl_f32.sum_unitary(v)), true
	} $else {
		return T{}, false
	}
}
