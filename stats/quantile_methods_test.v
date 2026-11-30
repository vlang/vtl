module stats

import math
import vtl

fn test_quantile_methods_match_numpy_estimator_examples() ! {
	values := vtl.from_1d([1.0, 2.0, 3.0, 4.0])!
	methods := [QuantileMethod.inverted_cdf, .averaged_inverted_cdf, .closest_observation,
		.interpolated_inverted_cdf, .hazen, .weibull, .linear, .median_unbiased, .normal_unbiased,
		.lower, .higher, .midpoint, .nearest]
	expected := [1.0, 1.5, 1.0, 1.0, 1.5, 1.25, 1.75, 1.4166666666666667, 1.4375, 1.0, 2.0, 1.5,
		2.0]
	for i, method in methods {
		actual := quantile_with_method(values, 0.25, method)!
		assert math.abs(actual - expected[i]) < 1e-12, '${method}: got ${actual}, expected ${expected[i]}'
		assert quantile_with_method(values, 0.0, method)! == 1.0, '${method}: q=0'
		assert quantile_with_method(values, 1.0, method)! == 4.0, '${method}: q=1'
	}
	assert quantile_with_method(values, 0.5, .closest_observation)! == 2.0
	assert quantile_with_method(values, 0.5, .nearest)! == 2.0
}

fn test_scalar_quantile_selection_matches_full_sort_for_every_estimator() ! {
	methods := [QuantileMethod.inverted_cdf, .averaged_inverted_cdf, .closest_observation,
		.interpolated_inverted_cdf, .hazen, .weibull, .linear, .median_unbiased, .normal_unbiased,
		.lower, .higher, .midpoint, .nearest]
	for size in [1, 2, 3, 17, 257, 4096] {
		mut values := []f64{len: size}
		for i in 0 .. size {
			values[i] = f64((i * 73 + size / 2) % size)
		}
		mut sorted := values.clone()
		sorted.sort()
		for q in [0.0, 0.01, 0.25, 0.5, 0.75, 0.99, 1.0] {
			for method in methods {
				mut selected := values.clone()
				actual := quantile_method_values(mut selected, q, method, true)
				expected := quantile_method_sorted(sorted, q, method)
				assert math.abs(actual - expected) < 1e-12, 'n=${size}, q=${q}, method=${method}: ${actual} != ${expected}'
			}
		}
	}
}

fn test_scalar_quantile_selection_scales_with_many_duplicate_values() ! {
	mut values := []f64{len: 100_000}
	for i in 0 .. values.len {
		values[i] = f64((i * 7919 + 17) % 1009) / 1009.0
	}
	mut sorted := values.clone()
	sorted.sort()
	mut selected := values.clone()
	actual := quantile_method_values(mut selected, 0.5, .linear, true)
	expected := quantile_method_sorted(sorted, 0.5, .linear)
	assert actual == expected
	tensor := vtl.from_array(values, [values.len])!
	assert quantile_with_method(tensor, 0.5, .linear)! == expected
}

fn test_quantile_methods_nan_axis_and_percentile_apis() ! {
	values := vtl.from_array([1.0, math.nan(), 3.0, 5.0, 7.0, 9.0], [2, 3])!
	ordinary := quantile_axis_with_method(values, 0.5, 1, .linear, false)!
	assert ordinary.shape == [2]
	assert math.is_nan(ordinary.get([0]))
	assert ordinary.get([1]) == 7.0
	ignored := nanquantiles_axis_with_method(values, [0.0, 0.5, 1.0], 1, .linear)!
	assert ignored.shape == [3, 2]
	assert ignored.to_array() == [1.0, 5.0, 2.0, 7.0, 3.0, 9.0]
	assert percentile_with_method(vtl.from_1d([1, 2, 3, 4])!, 25, .linear)! == 1.75
	assert percentiles_with_method(vtl.from_1d([1, 2, 3, 4])!, [25, 75], .linear)!.to_array() == [
		1.75,
		3.25,
	]
}

fn test_quantile_method_keepdims_validation_and_nan_only() ! {
	values := vtl.from_array([1.0, 2.0, 3.0, 4.0], [2, 2])!
	kept := quantile_axis_with_method(values, 0.5, 1, .linear, true)!
	assert kept.shape == [2, 1]
	assert kept.to_array() == [1.5, 3.5]
	all_nan := vtl.from_1d([math.nan(), math.nan()])!
	assert math.is_nan(nanquantile_with_method(all_nan, 0.5, .linear)!)
	if _ := quantile_with_method(values, 1.1, .linear) {
		assert false, 'out-of-range quantile must return an error'
	} else {
		assert true
	}
}

fn test_quantile_methods_reduce_multiple_axes_and_preserve_shapes() ! {
	values := vtl.from_array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], [2, 2, 2])!
	medians := quantile_axes_with_method(values, 0.5, [0, -1], .linear, false)!
	assert medians.shape == [2]
	assert medians.to_array() == [3.5, 5.5]
	levels := quantiles_axes_with_method(values, [0.5, 0.0, 1.0], [0, 2], .linear)!
	assert levels.shape == [3, 2]
	assert levels.to_array() == [3.5, 5.5, 1.0, 3.0, 6.0, 8.0]
	percentiles := percentiles_axes_with_method(values, [0, 25, 100], [0, 2], .linear)!
	assert percentiles.to_array() == [1.0, 3.0, 1.75, 3.75, 6.0, 8.0]
	kept := quantile_axes_with_method(values, 0.5, [0, 2], .linear, true)!
	assert kept.shape == [1, 2, 1]
	assert kept.to_array() == [3.5, 5.5]
	if _ := quantile_axes_with_method(values, 0.5, [1, 1], .linear, false) {
		assert false, 'duplicate axes must fail'
	}
}

fn test_nanquantile_methods_reduce_multiple_axes() ! {
	values := vtl.from_array([1.0, math.nan(), 3.0, 4.0, 5.0, 6.0, math.nan(), 8.0], [
		2,
		2,
		2,
	])!
	ordinary := quantile_axes_with_method(values, 0.5, [0, 2], .linear, false)!
	assert math.is_nan(ordinary.get([0]))
	assert math.is_nan(ordinary.get([1]))
	ignored := nanquantile_axes_with_method(values, 0.5, [0, 2], .linear, false)!
	assert ignored.to_array() == [5.0, 4.0]
	assert nanpercentiles_axes_with_method(values, [0, 50, 100], [0, 2], .linear)!.to_array() == [
		1.0,
		3.0,
		5.0,
		4.0,
		6.0,
		8.0,
	]
}

fn test_default_multi_axis_quantile_convenience_apis() ! {
	values := vtl.from_array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], [2, 2, 2])!
	assert quantile_axes(values, 0.5, [0, 2], false)!.to_array() == [3.5, 5.5]
	assert quantiles_axes(values, [0.0, 0.5, 1.0], [0, 2])!.to_array() == [1.0, 3.0, 3.5, 5.5,
		6.0, 8.0]
	assert percentile_axes(values, 50, [0, 2], true)!.shape == [1, 2, 1]
	assert percentiles_axes(values, [0, 50, 100], [0, 2])!.to_array() == [1.0, 3.0, 3.5, 5.5, 6.0,
		8.0]
	nan_values := vtl.from_array([1.0, math.nan(), 3.0, 4.0, 5.0, 6.0, math.nan(), 8.0], [
		2,
		2,
		2,
	])!
	assert nanquantile_axes(nan_values, 0.5, [0, 2], false)!.to_array() == [5.0, 4.0]
	assert nanquantiles_axes(nan_values, [0.0, 1.0], [0, 2])!.to_array() == [1.0, 3.0, 6.0, 8.0]
	assert nanpercentile_axes(nan_values, 50, [0, 2], false)!.to_array() == [5.0, 4.0]
	assert nanpercentiles_axes(nan_values, [0, 100], [0, 2])!.to_array() == [1.0, 3.0, 6.0, 8.0]
}

fn test_multi_quantile_keepdims_shapes_and_values() ! {
	values := vtl.from_array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], [2, 2, 2])!
	levels := quantiles_axes_with_method_keepdims(values, [0.0, 0.5, 1.0], [0, 2], .linear,
		true)!
	assert levels.shape == [3, 1, 2, 1]
	assert levels.to_array() == [1.0, 3.0, 3.5, 5.5, 6.0, 8.0]
	assert quantiles_axes_keepdims(values, [0.0, 0.5, 1.0], [0, 2], true)!.shape == [
		3,
		1,
		2,
		1,
	]
	assert percentiles_axes_with_method_keepdims(values, [0, 50, 100], [0, 2], .linear,
		true)!.shape == [3, 1, 2, 1]
	assert percentiles_axes_keepdims(values, [0, 50, 100], [0, 2], true)!.to_array() == [
		1.0,
		3.0,
		3.5,
		5.5,
		6.0,
		8.0,
	]
	nan_values := vtl.from_array([1.0, math.nan(), 3.0, 4.0, 5.0, 6.0, math.nan(), 8.0], [
		2,
		2,
		2,
	])!
	assert nanquantiles_axes_with_method_keepdims(nan_values, [0.0, 1.0], [0, 2], .linear,
		true)!.shape == [2, 1, 2, 1]
	assert nanquantiles_axes_keepdims(nan_values, [0.0, 1.0], [0, 2], true)!.to_array() == [
		1.0,
		3.0,
		6.0,
		8.0,
	]
	assert nanpercentiles_axes_with_method_keepdims(nan_values, [0, 100], [0, 2], .linear,
		true)!.shape == [2, 1, 2, 1]
	assert nanpercentiles_axes_keepdims(nan_values, [0, 100], [0, 2], true)!.to_array() == [
		1.0,
		3.0,
		6.0,
		8.0,
	]
}

fn test_single_axis_multi_quantile_keepdims_shapes_and_values() ! {
	values := vtl.from_array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])!
	levels := quantiles_axis_with_method_keepdims(values, [0.25, 0.75], -1, .linear, true)!
	assert levels.shape == [2, 2, 1]
	assert levels.to_array() == [1.5, 4.5, 2.5, 5.5]
	assert quantiles_axis_keepdims(values, [0.25, 0.75], 1, true)!.to_array() == [1.5, 4.5, 2.5,
		5.5]
	assert percentiles_axis_with_method_keepdims(values, [25, 75], 1, .linear,
		true)!.shape == [2, 2, 1]
	assert percentiles_axis_keepdims(values, [25, 75], 1, true)!.to_array() == [1.5, 4.5, 2.5,
		5.5]
	nan_values := vtl.from_array([1.0, math.nan(), 3.0, 4.0, 5.0, 6.0], [2, 3])!
	nan_levels := nanquantiles_axis_with_method_keepdims(nan_values, [0.0, 1.0], 1,
		.linear, true)!
	assert nan_levels.shape == [2, 2, 1]
	assert nan_levels.to_array() == [1.0, 4.0, 3.0, 6.0]
	assert nanquantiles_axis_keepdims(nan_values, [0.0, 1.0], -1, true)!.to_array() == [
		1.0,
		4.0,
		3.0,
		6.0,
	]
	assert nanpercentiles_axis_with_method_keepdims(nan_values, [0, 100], 1, .linear,
		true)!.shape == [2, 2, 1]
	assert nanpercentiles_axis_keepdims(nan_values, [0, 100], 1, true)!.to_array() == [
		1.0,
		4.0,
		3.0,
		6.0,
	]
}

fn test_quantile_selection_matches_sorted_reference_with_duplicates_and_nan() ! {
	mut data := []f64{len: 257}
	for i in 0 .. data.len {
		data[i] = f64((i * 7919 + 17) % 13) - 6.0 // heavy duplication
	}
	mut sorted := data.clone()
	sorted.sort()
	tensor := vtl.from_1d[f64](data)!
	for q in [0.0, 0.1, 0.25, 0.5, 0.77, 0.99, 1.0] {
		for method in [QuantileMethod.linear, .lower, .higher, .nearest, .midpoint] {
			want := quantile_method_sorted(sorted, q, method)
			assert quantile_with_method(tensor, q, method)! == want, '${method} q=${q}'
		}
	}
	// A strided view and an f32 tensor go through the generic copy path.
	grid := vtl.from_array[f64]([5, 1, 4, 2, 3, 6], [2, 3])!
	assert quantile_with_method(grid.transpose([1, 0])!, 0.5, .linear)! == 3.5
	assert quantile_with_method(vtl.from_1d[f32]([4, 1, 3, 2])!, 0.5, .linear)! == 2.5
	mut with_nan := data.clone()
	with_nan[200] = math.nan()
	assert math.is_nan(quantile_with_method(vtl.from_1d[f64](with_nan)!, 0.5, .linear)!)
}
