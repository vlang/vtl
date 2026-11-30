module la

import math
import vtl

fn test_vector_norm_supports_common_orders() ! {
	values := vtl.from_1d([3.0, -4.0, 0.0])!
	assert vector_norm(values, 1)!.get_nth(0) == 7.0
	assert vector_norm(values, 2)!.get_nth(0) == 5.0
	assert vector_norm(values, 0)!.get_nth(0) == 2.0
	assert vector_norm(values, math.inf(1))!.get_nth(0) == 4.0
	assert vector_norm(values, math.inf(-1))!.get_nth(0) == 0.0
	assert vector_norm(values, -1)!.get_nth(0) == 0.0
	positive_values := vtl.from_1d([3.0, 4.0])!
	assert math.abs(vector_norm(positive_values, -1)!.get_nth(0) - (12.0 / 7.0)) < 1e-12
	assert math.abs(vector_norm(positive_values, 3)!.get_nth(0) - math.pow(91.0, 1.0 / 3.0)) < 1e-12
}

fn test_vector_norm_axis_retains_dimensions_for_strided_views() ! {
	values := vtl.from_2d([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])!.transpose([1, 0])!
	rows := vector_norm_axis(values, 2, 1)!
	assert rows.shape == [3]
	assert math.abs(rows.get([0]) - math.sqrt(17.0)) < 1e-12
	assert math.abs(rows.get([1]) - math.sqrt(29.0)) < 1e-12
	assert math.abs(rows.get([2]) - math.sqrt(45.0)) < 1e-12
	rows_keepdims := vector_norm_axis_keepdims(values, 2, 1)!
	assert rows_keepdims.shape == [3, 1]
	columns := vector_norm_axis(values, 2, -2)!
	assert columns.shape == [2]
	assert math.abs(columns.get([0]) - math.sqrt(14.0)) < 1e-12
	assert math.abs(columns.get([1]) - math.sqrt(77.0)) < 1e-12
	vector := vtl.from_1d([3.0, 4.0])!
	scalar := vector_norm_axis(vector, 2, 0)!
	assert scalar.rank() == 0
	assert scalar.get([]) == 5.0
}

fn test_vector_norm_axes_reduces_axis_tuples_and_keeps_dimensions() ! {
	values := vtl.from_array([f64(1), 2, 3, 4, 5, 6, 7, 8], [2, 2, 2])!
	got := vector_norm_axes(values, 2, [0, 2], false)!
	assert got.shape == [2]
	assert math.abs(got.get([0]) - math.sqrt(66.0)) < 1e-12
	assert math.abs(got.get([1]) - math.sqrt(138.0)) < 1e-12
	kept := vector_norm_axes(values, 2, [-1, 0], true)!
	assert kept.shape == [1, 2, 1]
	assert math.abs(kept.get([0, 0, 0]) - math.sqrt(66.0)) < 1e-12
	assert math.abs(kept.get([0, 1, 0]) - math.sqrt(138.0)) < 1e-12
	transposed := values.transpose([2, 1, 0])!
	strided := vector_norm_axes(transposed, 2, [0, 2], false)!
	assert strided.shape == [2]
	assert math.abs(strided.get([0]) - math.sqrt(66.0)) < 1e-12
	assert math.abs(strided.get([1]) - math.sqrt(138.0)) < 1e-12
}

fn test_vector_norm_axes_rejects_invalid_and_duplicate_axes() ! {
	values := vtl.from_2d([[1.0, 2.0], [3.0, 4.0]])!
	if _ := vector_norm_axes(values, 2, [0, -2], false) {
		assert false, 'duplicate normalized axes must be rejected'
	}
	if _ := vector_norm_axes(values, 2, [2], false) {
		assert false, 'out-of-range axes must be rejected'
	}
	if _ := vector_norm_axes(values, 2, [], false) {
		assert false, 'empty axes must be rejected'
	}
}

fn test_vector_norm_axes_two_norm_scales_extreme_values_and_propagates_nan() ! {
	large := vtl.from_1d([1e308, 1e308])!
	large_norm := vector_norm_axes(large, 2, [0], false)!
	assert math.abs(large_norm.get([]) / 1e308 - math.sqrt(2.0)) < 1e-12
	small := vtl.from_1d([1e-308, 1e-308])!
	small_norm := vector_norm_axes(small, 2, [0], false)!
	assert math.abs(small_norm.get([]) / 1e-308 - math.sqrt(2.0)) < 1e-12
	infinite := vtl.from_1d([math.inf(1), 1.0])!
	assert math.is_inf(vector_norm_axes(infinite, 2, [0], false)!.get([]), 1)
	nan_and_infinite := vtl.from_1d([math.inf(1), math.nan()])!
	assert math.is_nan(vector_norm_axes(nan_and_infinite, 2, [0], false)!.get([]))
}

fn test_vector_norm_uses_logical_start_for_contiguous_offset_views() ! {
	base := vtl.from_1d([100.0, 3.0, 4.0, 200.0])!
	view := base.slice([1, 3])!
	assert view.is_row_major_contiguous()
	assert vector_norm(view, 2)!.get_nth(0) == 5.0
	assert vector_norm_axes(view, 2, [0], false)!.get([]) == 5.0
}

fn test_vector_norm_scales_large_finite_values() ! {
	values := vtl.from_1d([1e308, 1e308])!
	got := vector_norm(values, 2)!.get_nth(0)
	assert math.abs(got / 1e308 - math.sqrt(2.0)) < 1e-12
}

fn test_vector_norm_f32_contiguous_and_offset_views() ! {
	values := vtl.from_1d([f32(3), 4])!
	assert vector_norm(values, 2)!.get_nth(0) == 5.0
	assert vector_norm_axes(values, 2, [0], false)!.get([]) == 5.0
	base := vtl.from_1d([f32(100), 3, 4, 200])!
	view := base.slice([1, 3])!
	assert view.is_row_major_contiguous()
	assert vector_norm(view, 2)!.get_nth(0) == 5.0
}

fn test_vector_norm_f32_contiguous_scales_extreme_values() ! {
	large := vtl.from_1d([f32(1e30), f32(1e30)])!
	large_norm := vector_norm(large, 2)!.get_nth(0)
	assert math.abs(large_norm / 1e30 - math.sqrt(2.0)) < 1e-6
	small := vtl.from_1d([f32(1e-30), f32(1e-30)])!
	small_norm := vector_norm(small, 2)!.get_nth(0)
	assert math.abs(small_norm / 1e-30 - math.sqrt(2.0)) < 1e-6
}

fn test_vector_norm_empty_semantics_and_invalid_order_or_axis() {
	empty := vtl.from_1d([]f64{})!
	assert vector_norm(empty, 2)!.get_nth(0) == 0.0
	assert vector_norm(empty, 0)!.get_nth(0) == 0.0
	if _ := vector_norm(empty, -1) {
		assert false, 'negative order must reject empty tensors'
	}
	if _ := vector_norm(empty, math.inf(1)) {
		assert false, 'infinite order must reject empty tensors'
	}
	values := vtl.from_2d([[1.0, 2.0], [3.0, 4.0]])!
	if _ := vector_norm(values, math.nan()) {
		assert false, 'vector_norm must reject a NaN order'
	}
	if _ := vector_norm_axis(values, 2, 2) {
		assert false, 'vector_norm_axis must reject an invalid axis'
	}
	empty_axis := vtl.empty[f64]([2, 0])
	assert vector_norm_axis(empty_axis, 2, 1)!.to_array() == [0.0, 0.0]
	if _ := vector_norm_axis(empty_axis, -1, 1) {
		assert false, 'negative order must reject an empty reduction axis'
	}
}

fn test_vector_norm_zero_order_counts_nan_as_nonzero() ! {
	values := vtl.from_1d([0.0, math.nan(), 2.0])!
	assert vector_norm(values, 0)!.get_nth(0) == 2.0
	assert math.is_nan(vector_norm(values, 2)!.get_nth(0))
}

fn test_vector_norm2_single_pass_matches_scaled_reference_and_falls_back() ! {
	// Lengths straddle the four-way unrolled block and its tail.
	for n in [1, 2, 3, 4, 5, 8, 13, 100] {
		mut values := []f64{len: n}
		mut expected := 0.0
		for i in 0 .. n {
			values[i] = f64(i % 7) - 3.5
			expected += values[i] * values[i]
		}
		got := vector_norm_axes(vtl.from_1d[f64](values)!, 2, [0], false)!.get([])
		assert math.abs(got - math.sqrt(expected)) <= 1e-12 * math.sqrt(expected)
	}
	// All-zero input falls below the fast-path range and still returns zero.
	assert vector_norm_axes(vtl.from_1d[f64]([0.0, 0.0, 0.0])!, 2, [0], false)!.get([]) == 0.0
	// Mixed tiny and huge entries must not overflow or lose the small part.
	mixed := vtl.from_1d[f64]([3e-200, 4e-200])!
	assert math.abs(vector_norm_axes(mixed, 2, [0], false)!.get([]) / 5e-200 - 1.0) < 1e-12
	// NaN anywhere (also past the unrolled block) propagates; infinity wins otherwise.
	nan_tail := vtl.from_1d[f64]([1.0, 2.0, 3.0, 4.0, math.nan()])!
	assert math.is_nan(vector_norm_axes(nan_tail, 2, [0], false)!.get([]))
	inf_tail := vtl.from_1d[f64]([1.0, 2.0, 3.0, 4.0, math.inf(-1)])!
	assert math.is_inf(vector_norm_axes(inf_tail, 2, [0], false)!.get([]), 1)
	// A strided view takes the generic path and agrees with the dense result.
	base := vtl.from_array[f64]([3.0, 0.0, 4.0, 0.0], [2, 2])!
	assert vector_norm_axes(base.transpose([1, 0])!, 2, [0, 1], false)!.get([]) == 5.0
}
