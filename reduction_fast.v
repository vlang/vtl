module vtl

import vsl.float.float32 as vsl_f32
import vsl.float.float64 as vsl_f64

// Dense f64/f32 arg-extrema routed through the vsl AVX2 kernels. Returns
// ok=false for other dtypes and for slices shorter than the threshold, so
// callers keep their scalar loops. The first NaN wins and ties keep the lowest
// index, exactly as the scalar loops do; callers read the extremum value back
// at the returned index, so signed zeros resolve to the first occurrence.
const reduce_fast_min_len = 32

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
