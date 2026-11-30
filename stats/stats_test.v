module stats

import vtl
import math
import math.complex as cmplx

fn test_variance_uses_f64_for_integer_input_and_ddof() {
	data := vtl.from_1d([1, 2, 3])!
	population := variance(data, VarianceData{})!
	sample := variance(data, VarianceData{
		ddof: 1
	})!
	assert math.abs(population - (2.0 / 3.0)) < 1e-12
	assert math.abs(sample - 1.0) < 1e-12
	assert math.abs(std(data, VarianceData{})! - math.sqrt(2.0 / 3.0)) < 1e-12
}

fn test_variance_is_stable_for_values_with_large_offset() {
	data := vtl.from_1d([1e15 + 1.0, 1e15 + 2.0, 1e15 + 3.0, 1e15 + 4.0])!
	assert math.abs(variance(data, VarianceData{})! - 1.25) < 1e-6
}

fn test_global_moments_keepdims_shapes_and_empty_behavior() ! {
	values := vtl.from_array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])!
	mean_kept := mean_with_keepdims(values, true)!
	variance_kept := variance_with_keepdims(values, 0, true)!
	std_kept := std_with_keepdims(values, 0, true)!
	assert mean_kept.shape == [1, 1]
	assert mean_kept.get_nth(0) == 3.5
	assert math.abs(variance_kept.get_nth(0) - 35.0 / 12.0) < 1e-12
	assert math.abs(std_kept.get_nth(0) - math.sqrt(35.0 / 12.0)) < 1e-12
	assert mean_with_keepdims(values, false)!.shape == []int{}
	assert variance_with_keepdims(values, 1, false)!.shape == []int{}
	if _ := variance_with_keepdims(values, 6, true) {
		assert false, 'global variance must reject insufficient observations'
	}

	empty := vtl.empty[f64]([2, 0])
	assert mean_with_keepdims(empty, true)!.shape == [1, 1]
	assert mean_with_keepdims(empty, true)!.get_nth(0) == 0.0
}

fn test_variance_rejects_undefined_inputs() {
	empty := vtl.from_1d([]f64{})!
	assert_variance_error(empty, VarianceData{})
	data := vtl.from_1d([1.0, 2.0])!
	assert_variance_error(data, VarianceData{
		ddof: 2
	})
	assert_variance_error(data, VarianceData{
		ddof: -1
	})
}

fn assert_variance_error[T](t &vtl.Tensor[T], data VarianceData) {
	_ := variance(t, data) or { return }
	assert false, 'expected variance to reject invalid input'
}

fn test_freq() {
	// Tests were also verified on Wolfram Alpha
	data := vtl.from_1d([10.0, 10.0, 5.9, 2.7])!
	mut o := freq(data, 10.0)
	assert o == 2
	o = freq(data, 2.7)
	assert o == 1
	o = freq(data, 15)
	assert o == 0
}

fn tst_res(str1 string, str2 string) bool {
	if (math.abs(str1.f64() - str2.f64())) < 1e-5 {
		return true
	}
	return false
}

fn test_mean() {
	// Tests were also verified on Wolfram Alpha
	mut data := vtl.from_1d([f64(10.0), f64(4.45), f64(5.9), f64(2.7)])!
	mut o := mean(data)
	// Some issue with precision comparison in f64 using == operator hence serializing to string
	assert tst_res(o.str(), '5.762500')
	data = vtl.from_1d([f64(-3.0), f64(67.31), f64(4.4), f64(1.89)])!
	o = mean(data)
	// Some issue with precision comparison in f64 using == operator hence serializing to string
	assert tst_res(o.str(), '17.650000')
	data = vtl.from_1d([f64(12.0), f64(7.88), f64(76.122), f64(54.83)])!
	o = mean(data)
	// Some issue with precision comparison in f64 using == operator hence serializing to string
	assert tst_res(o.str(), '37.708000')
}

fn test_complex_scalar_sum_product_and_mean() ! {
	values := vtl.from_1d([
		cmplx.Complex{ re: 1, im: 2 },
		cmplx.Complex{ re: 3, im: 4 },
	])!
	assert sum(values) == cmplx.Complex{ re: 4, im: 6 }
	assert prod(values) == cmplx.Complex{ re: -5, im: 10 }
	assert mean(values) == cmplx.Complex{ re: 2, im: 3 }
	assert sum_with_keepdims(values, true)!.get_nth(0) == cmplx.Complex{ re: 4, im: 6 }
	assert prod_with_keepdims(values, true)!.shape == [1]

	empty := vtl.from_1d([]cmplx.Complex{})!
	assert sum(empty) == cmplx.Complex{ re: 0, im: 0 }
	assert prod(empty) == cmplx.Complex{ re: 1, im: 0 }
	assert sum_with_keepdims(empty, true)!.get_nth(0) == cmplx.Complex{ re: 0, im: 0 }
	assert prod_with_keepdims(empty, true)!.get_nth(0) == cmplx.Complex{ re: 1, im: 0 }
	empty_mean := mean(empty)
	assert math.is_nan(empty_mean.re)
	assert math.is_nan(empty_mean.im)
}

fn test_global_sum_product_keepdims_shapes_and_empty_identities() ! {
	values := vtl.from_array([1, 2, 3, 4], [2, 2])!
	sum_kept := sum_with_keepdims(values, true)!
	product_kept := prod_with_keepdims(values, true)!
	assert sum_kept.shape == [1, 1]
	assert sum_kept.to_array() == [10]
	assert product_kept.shape == [1, 1]
	assert product_kept.to_array() == [24]
	assert sum_with_keepdims(values, false)!.shape == []int{}
	assert prod_with_keepdims(values, false)!.get_nth(0) == 24

	empty := vtl.empty[int]([2, 0])
	assert sum_with_keepdims(empty, true)!.shape == [1, 1]
	assert sum_with_keepdims(empty, true)!.get_nth(0) == 0
	assert prod_with_keepdims(empty, true)!.get_nth(0) == 1

	scalar := vtl.from_array[int]([7], []int{})!
	assert sum_with_keepdims(scalar, true)!.shape == []int{}
	assert prod_with_keepdims(scalar, true)!.get_nth(0) == 7
}

fn test_quantile_linear_interpolates_and_sorts_copy() {
	data := vtl.from_1d([30.0, 0.0, 20.0, 10.0])!
	assert math.abs(quantile_linear(data, 0.25)! - 7.5) < 1e-12
	assert math.abs(quantile_linear(data, 0.5)! - 15.0) < 1e-12
	assert quantile_linear(data, 0.0)! == 0.0
	assert quantile_linear(data, 1.0)! == 30.0
	assert data.array_equal(vtl.from_1d([30.0, 0.0, 20.0, 10.0])!)
}

fn test_quantile_linear_supports_integer_tensors() {
	data := vtl.from_1d([1, 3, 2, 4])!
	assert quantile_linear(data, 0.5)! == 2.5
}

fn test_quantile_linear_handles_duplicate_values_and_unsorted_extremes() {
	data := vtl.from_1d([9.0, 3.0, 3.0, -4.0, 12.0])!
	assert quantile_linear(data, 0.0)! == -4.0
	assert quantile_linear(data, 0.5)! == 3.0
	assert quantile_linear(data, 0.625)! == 6.0
	assert quantile_linear(data, 1.0)! == 12.0
}

fn test_quantile_linear_propagates_nan() {
	data := vtl.from_1d([1.0, math.nan(), 2.0])!
	assert math.is_nan(quantile_linear(data, 0.5)!)
}

fn test_quantile_linear_rejects_invalid_input() {
	data := vtl.from_1d([1.0, 2.0])!
	expect_quantile_error(data, -0.1)
	expect_quantile_error(data, 1.1)
	empty := vtl.from_1d([]f64{})!
	if _ := quantile_linear(empty, 0.5) {
		assert false, 'empty input must return an error'
	} else {
		assert true
	}
}

fn test_percentile_linear_aliases_quantile_and_axis_quantile_retains_axis() ! {
	values := vtl.from_array([1.0, 10.0, 3.0, 20.0, 5.0, 30.0], [3, 2])!
	assert percentile_linear(values, 50)! == quantile_linear(values, 0.5)!
	assert percentile_linear(values, 50)! == 7.5
	columns := quantile_axis(values, 0.5, 0)!
	assert columns.shape == [1, 2]
	assert columns.get([0, 0]) == 3.0
	assert columns.get([0, 1]) == 20.0
	percentile_columns := percentile_axis(values, 50, 0)!
	assert percentile_columns.shape == [1, 2]
	assert percentile_columns.to_array() == [3.0, 20.0]
	percentile_rows := percentile_axis_squeeze(values, 50, 1)!
	assert percentile_rows.shape == [3]
	assert percentile_rows.to_array() == [5.5, 11.5, 17.5]
	percentile_values := percentiles_linear(values, [25, 50, 75])!
	assert percentile_values.to_array() == [3.5, 7.5, 17.5]
	percentile_values_axis := percentiles_axis(values, [25, 50, 75], 0)!
	assert percentile_values_axis.shape == [3, 2]
	assert percentile_values_axis.to_array() == [2.0, 15.0, 3.0, 20.0, 4.0, 25.0]
	rows := quantile_axis(values, 0.5, -1)!
	assert rows.shape == [3, 1]
	assert rows.get([0, 0]) == 5.5
	assert rows.get([2, 0]) == 17.5
}

fn test_quantile_axis_squeeze_matches_numpy_output_shape() ! {
	values := vtl.from_array([1.0, 10.0, 3.0, 20.0, 5.0, 30.0], [3, 2])!
	rows := quantile_axis_squeeze(values, 0.5, 1)!
	assert rows.shape == [3]
	assert rows.to_array() == [5.5, 11.5, 17.5]
	columns := quantile_axis_squeeze(values, 0.5, 0)!
	assert columns.shape == [2]
	assert columns.to_array() == [3.0, 20.0]
	nan_values := vtl.from_array([1.0, math.nan(), 3.0, 5.0], [2, 2])!
	nan_rows := nanquantile_axis_squeeze(nan_values, 0.5, 1)!
	assert nan_rows.shape == [2]
	assert nan_rows.to_array() == [1.0, 4.0]
	vector := vtl.from_1d([1.0, 3.0, 5.0])!
	scalar := quantile_axis_squeeze(vector, 0.5, 0)!
	assert scalar.shape.len == 0
	assert scalar.get([]) == 3.0
}

fn expect_quantile_error(data &vtl.Tensor[f64], q f64) {
	quantile_linear(data, q) or { return }
	panic('expected invalid quantile to return an error')
}

fn test_geometric_mean() {
	// Tests were also verified on Wolfram Alpha
	mut data := vtl.from_1d([f64(10.0), f64(4.45), f64(5.9), f64(2.7)])!
	mut o := geometric_mean(data)
	// Some issue with precision comparison in f64 using == operator hence serializing to string
	assert tst_res(o.str(), '5.15993')
	data = vtl.from_1d([f64(-3.0), f64(67.31), f64(4.4), f64(1.89)])!
	o = geometric_mean(data)
	// Some issue with precision comparison in f64 using == operator hence serializing to string
	ok := o.str() == 'nan' || o.str() == '-nan' || o.str() == '-1.#IND00' || o == f64(0)
		|| o.str() == '-nan(ind)'
	assert ok // Because in math it yields a complex number
	data = vtl.from_1d([f64(12.0), f64(7.88), f64(76.122), f64(54.83)])!
	o = geometric_mean(data)
	// Some issue with precision comparison in f64 using == operator hence serializing to string
	assert tst_res(o.str(), '25.064496')
}

fn test_harmonic_mean() {
	// Tests were also verified on Wolfram Alpha
	mut data := vtl.from_1d([f64(10.0), f64(4.45), f64(5.9), f64(2.7)])!
	mut o := harmonic_mean(data)
	// Some issue with precision comparison in f64 using == operator hence serializing to string
	assert tst_res(o.str(), '4.626519')
	data = vtl.from_1d([f64(-3.0), f64(67.31), f64(4.4), f64(1.89)])!
	o = harmonic_mean(data)
	// Some issue with precision comparison in f64 using == operator hence serializing to string
	assert tst_res(o.str(), '9.134577')
	data = vtl.from_1d([f64(12.0), f64(7.88), f64(76.122), f64(54.83)])!
	o = harmonic_mean(data)
	// Some issue with precision comparison in f64 using == operator hence serializing to string
	assert tst_res(o.str(), '16.555477')
}

fn test_median() {
	data := vtl.from_1d([10.0, 0.0, 20.0, 30.0])!
	assert median(data) == 15.0
	assert data.to_array() == [10.0, 0.0, 20.0, 30.0]
	unsorted_odd := vtl.from_1d([22.0, 5.9, 2.7, 10.0, 4.45])!
	assert median(unsorted_odd) == 5.9
	integer_data := vtl.from_1d([1, 3, 2, 4])!
	assert median(integer_data) == 2.5
	nan_values := vtl.from_1d([1.0, math.nan(), 3.0])!
	assert math.is_nan(median(nan_values))
	empty := vtl.from_1d([]f64{})!
	assert math.is_nan(median(empty))
}

fn test_mode() {
	// Tests were also verified on Wolfram Alpha
	mut data := vtl.from_1d([f64(2.7), f64(2.7), f64(4.45), f64(5.9), f64(10.0)])!
	mut o := mode(data)
	assert o == f64(2.7)
	data = vtl.from_1d([f64(-3.0), f64(1.89), f64(1.89), f64(1.89), f64(9), f64(4.4), f64(4.4),
		f64(9), f64(67.31)])!
	o = mode(data)
	assert o == f64(1.89)
	// Testing greedy nature
	data = vtl.from_1d([f64(2.0), f64(4.0), f64(2.0), f64(4.0)])!
	o = mode(data)
	assert o == f64(2.0)
}

fn test_rms() {
	// Tests were also verified on Wolfram Alpha
	mut data := vtl.from_1d([f64(10.0), f64(4.45), f64(5.9), f64(2.7)])!
	mut o := rms(data)
	// Some issue with precision comparison in f64 using == operator hence serializing to string
	assert tst_res(o.str(), '6.362046')
	data = vtl.from_1d([f64(-3.0), f64(67.31), f64(4.4), f64(1.89)])!
	o = rms(data)
	// Some issue with precision comparison in f64 using == operator hence serializing to string
	assert tst_res(o.str(), '33.773393')
	data = vtl.from_1d([f64(12.0), f64(7.88), f64(76.122), f64(54.83)])!
	o = rms(data)
	// Some issue with precision comparison in f64 using == operator hence serializing to string
	assert tst_res(o.str(), '47.452561')
}

fn test_rms_matches_for_transposed_views() ! {
	values := vtl.from_2d([[3.0, 4.0], [0.0, 0.0]])!
	transposed := values.transpose([1, 0])!
	assert math.abs(rms(values) - rms(transposed)) < 1e-12
}

fn test_population_variance() {
	// Tests were also verified on Wolfram Alpha
	mut data := vtl.from_1d([f64(10.0), f64(4.45), f64(5.9), f64(2.7)])!
	mut o := population_variance(data)
	// Some issue with precision comparison in f64 using == operator hence serializing to string
	assert tst_res(o.str(), '7.269219')
	data = vtl.from_1d([f64(-3.0), f64(67.31), f64(4.4), f64(1.89)])!
	o = population_variance(data)
	// Some issue with precision comparison in f64 using == operator hence serializing to string
	assert tst_res(o.str(), '829.119550')
	data = vtl.from_1d([f64(12.0), f64(7.88), f64(76.122), f64(54.83)])!
	o = population_variance(data)
	// Some issue with precision comparison in f64 using == operator hence serializing to string
	assert tst_res(o.str(), '829.852282')
	odd_length := vtl.from_1d([f64(1), 2, 3, 4, 5, 6, 7])!
	assert population_variance(odd_length) == 4.0
	assert sample_variance(odd_length) == f64(28) / 6.0
}

fn test_population_variance_matches_for_transposed_views() ! {
	values := vtl.from_2d([[1.0, 10.0], [3.0, 20.0], [5.0, 30.0]])!
	transposed := values.transpose([1, 0])!
	assert math.abs(population_variance(values) - population_variance(transposed)) < 1e-12
	assert math.abs(tss(values) - tss(transposed)) < 1e-12
}

fn test_sample_variance() {
	// Tests were also verified on Wolfram Alpha
	mut data := vtl.from_1d([f64(10.0), f64(4.45), f64(5.9), f64(2.7)])!
	mut o := sample_variance(data)
	// Some issue with precision comparison in f64 using == operator hence serializing to string
	assert tst_res(o.str(), '9.692292')
	data = vtl.from_1d([f64(-3.0), f64(67.31), f64(4.4), f64(1.89)])!
	o = sample_variance(data)
	// Some issue with precision comparison in f64 using == operator hence serializing to string
	assert tst_res(o.str(), '1105.492733')
	data = vtl.from_1d([f64(12.0), f64(7.88), f64(76.122), f64(54.83)])!
	o = sample_variance(data)
	// Some issue with precision comparison in f64 using == operator hence serializing to string
	assert tst_res(o.str(), '1106.469709')
}

fn test_population_stddev() {
	// Tests were also verified on Wolfram Alpha
	mut data := vtl.from_1d([f64(10.0), f64(4.45), f64(5.9), f64(2.7)])!
	mut o := population_stddev(data)
	// Some issue with precision comparison in f64 using == operator hence serializing to string
	assert tst_res(o.str(), '2.696149')
	data = vtl.from_1d([f64(-3.0), f64(67.31), f64(4.4), f64(1.89)])!
	o = population_stddev(data)
	// Some issue with precision comparison in f64 using == operator hence serializing to string
	assert tst_res(o.str(), '28.794436')
	data = vtl.from_1d([f64(12.0), f64(7.88), f64(76.122), f64(54.83)])!
	o = population_stddev(data)
	// Some issue with precision comparison in f64 using == operator hence serializing to string
	assert tst_res(o.str(), '28.807157')
}

fn test_sample_stddev() {
	// Tests were also verified on Wolfram Alpha
	mut data := vtl.from_1d([f64(10.0), f64(4.45), f64(5.9), f64(2.7)])!
	mut o := sample_stddev(data)
	// Some issue with precision comparison in f64 using == operator hence serializing to string
	assert tst_res(o.str(), '3.113245')
	data = vtl.from_1d([f64(-3.0), f64(67.31), f64(4.4), f64(1.89)])!
	o = sample_stddev(data)
	// Some issue with precision comparison in f64 using == operator hence serializing to string
	assert tst_res(o.str(), '33.248951')
	data = vtl.from_1d([f64(12.0), f64(7.88), f64(76.122), f64(54.83)])!
	o = sample_stddev(data)
	// Some issue with precision comparison in f64 using == operator hence serializing to string
	assert tst_res(o.str(), '33.263639')
}

fn test_absdev() {
	// Tests were also verified on Wolfram Alpha
	mut data := vtl.from_1d([f64(10.0), f64(4.45), f64(5.9), f64(2.7)])!
	mut o := absdev(data)
	// Some issue with precision comparison in f64 using == operator hence serializing to string
	assert tst_res(o.str(), '2.187500')
	data = vtl.from_1d([f64(-3.0), f64(67.31), f64(4.4), f64(1.89)])!
	o = absdev(data)
	// Some issue with precision comparison in f64 using == operator hence serializing to string
	assert tst_res(o.str(), '24.830000')
	data = vtl.from_1d([f64(12.0), f64(7.88), f64(76.122), f64(54.83)])!
	o = absdev(data)
	// Some issue with precision comparison in f64 using == operator hence serializing to string
	assert tst_res(o.str(), '27.768000')
}

fn test_min() {
	// Tests were also verified on Wolfram Alpha
	mut data := vtl.from_1d([f64(10.0), f64(4.45), f64(5.9), f64(2.7)])!
	mut o := min(data)
	assert o == f64(2.7)
	data = vtl.from_1d([f64(-3.0), f64(67.31), f64(4.4), f64(1.89)])!
	o = min(data)
	assert o == f64(-3.0)
	data = vtl.from_1d([f64(12.0), f64(7.88), f64(76.122), f64(54.83)])!
	o = min(data)
	assert o == f64(7.88)
}

fn test_max() {
	// Tests were also verified on Wolfram Alpha
	mut data := vtl.from_1d([f64(10.0), f64(4.45), f64(5.9), f64(2.7)])!
	mut o := max(data)
	assert o == f64(10.0)
	data = vtl.from_1d([f64(-3.0), f64(67.31), f64(4.4), f64(1.89)])!
	o = max(data)
	assert o == f64(67.31)
	data = vtl.from_1d([f64(12.0), f64(7.88), f64(76.122), f64(54.83)])!
	o = max(data)
	assert o == f64(76.122)
}

fn test_minmax_indices_keep_first_tie_without_copying() {
	data := vtl.from_1d([f64(3), f64(1), f64(4), f64(1)])!
	min_value, max_value := minmax(data)
	min_at, max_at := minmax_index(data)
	assert min_value == 1
	assert max_value == 4
	assert min_at == 1
	assert max_at == 2
	assert min_index(data) == min_at
	assert max_index(data) == max_at
}

fn test_range() {
	// Tests were also verified on Wolfram Alpha
	mut data := vtl.from_1d([f64(10.0), f64(4.45), f64(5.9), f64(2.7)])!
	mut o := range(data)
	assert o == f64(7.3)
	data = vtl.from_1d([f64(-3.0), f64(67.31), f64(4.4), f64(1.89)])!
	o = range(data)
	assert o == f64(70.31)
	data = vtl.from_1d([f64(12.0), f64(7.88), f64(76.122), f64(54.83)])!
	o = range(data)
	assert o == f64(68.242)
}

fn test_sum() {
	// Tests were also verified on Wolfram Alpha
	mut data := vtl.from_1d([f64(10.0), f64(4.45), f64(5.9), f64(2.7)])!
	mut o := sum(data)
	// Some issue with precision comparison in f64 using == operator hence serializing to string
	assert tst_res(o.str(), '23.05')
	data = vtl.from_1d([f64(-3.0), f64(67.31), f64(4.4), f64(1.89)])!
	o = sum(data)
	// Some issue with precision comparison in f64 using == operator hence serializing to string
	assert tst_res(o.str(), '70.6')
	data = vtl.from_1d([f64(12.0), f64(7.88), f64(76.122), f64(54.83)])!
	o = sum(data)
	// Some issue with precision comparison in f64 using == operator hence serializing to string
	assert tst_res(o.str(), '150.832')
}

fn test_sum_preserves_logical_order_for_column_major_views() {
	values := vtl.from_2d([[1e16, 1.0], [-1e16, 1.0]])!.transpose([1, 0])!
	assert sum(values) == 2.0
	assert sum_accurate(values) == 2.0
}

fn test_sum_accurate_preserves_small_floating_point_contributions() {
	values := vtl.from_1d([1e16, 1.0, -1e16])!
	assert sum(values) == 0.0
	assert sum_accurate(values) == 1.0

	f32_values := vtl.from_1d([f32(1e8), 1.0, -1e8])!
	assert sum_accurate(f32_values) == 1.0

	integer_values := vtl.from_1d([1, 2, 3])!
	assert sum_accurate(integer_values) == sum(integer_values)
}

fn test_sum_accurate_preserves_non_finite_sum_semantics() {
	values := vtl.from_1d([math.inf(1), 1.0])!
	assert math.is_inf(sum_accurate(values), 1)

	nan_values := vtl.from_1d([math.nan(), 1.0])!
	assert math.is_nan(sum_accurate(nan_values))

	overflowing := vtl.from_1d([1e308, 1e308, -1e308])!
	assert math.is_inf(sum_accurate(overflowing), 1)
}

fn test_global_min_max_and_indices_propagate_nan() {
	values := vtl.from_1d([1.0, math.nan(), 2.0])!
	assert math.is_nan(min(values))
	assert math.is_nan(max(values))
	min_value, max_value := minmax(values)
	assert math.is_nan(min_value)
	assert math.is_nan(max_value)
	assert min_index(values) == 1
	assert max_index(values) == 1
	min_at, max_at := minmax_index(values)
	assert min_at == 1
	assert max_at == 1

	f32_values := vtl.from_1d([f32(1), 2, f32(math.nan())])!
	f32_min := min(f32_values)
	f32_max := max(f32_values)
	assert f32_min != f32_min
	assert f32_max != f32_max
}

fn test_contiguous_sum_handles_unrolled_tail() {
	values := vtl.from_1d([f64(1), 2, 3, 4, 5, 6, 7])!
	assert sum(values) == 28.0
}

fn test_prod() {
	// Tests were also verified on Wolfram Alpha
	mut data := vtl.from_1d([f64(10.0), f64(4.45), f64(5.9), f64(2.7)])!
	mut o := prod(data)
	// Some issue with precision comparison in f64 using == operator hence serializing to string
	assert tst_res(o.str(), '708.885')
	data = vtl.from_1d([f64(-3.0), f64(67.31), f64(4.4), f64(1.89)])!
	o = prod(data)
	// Some issue with precision comparison in f64 using == operator hence serializing to string
	assert tst_res(o.str(), '-1679.24988')
	data = vtl.from_1d([f64(12.0), f64(7.88), f64(76.122), f64(54.83)])!
	o = prod(data)
	// Some issue with precision comparison in f64 using == operator hence serializing to string
	assert tst_res(o.str(), '394671.621226')
}

fn test_passing_empty() {
	data := vtl.from_1d([]f64{})!
	assert freq(data, 0) == 0
	assert mean(data) == f64(0)
	assert geometric_mean(data) == f64(0)
	assert harmonic_mean(data) == f64(0)
	assert math.is_nan(median(data))
	assert mode(data) == f64(0)
	assert rms(data) == f64(0)
	assert population_variance(data) == f64(0)
	assert sample_variance(data) == f64(0)
	assert population_stddev(data) == f64(0)
	assert sample_stddev(data) == f64(0)
	assert absdev(data) == f64(0)
	assert min(data) == f64(0)
	assert max(data) == f64(0)
	assert range(data) == f64(0)
	assert sum(data) == f64(0)
	assert prod(data) == f64(1)
}

fn test_extrema_dense_fast_path_matches_strided_views_and_nan() ! {
	data := [3.0, -1.0, 7.0, 7.0, -1.0, 2.0, 0.5, 4.0]
	dense := vtl.from_array[f64](data, [2, 4])!
	strided := dense.transpose([1, 0])!
	assert min(dense) == -1.0
	assert max(dense) == 7.0
	assert min_index(dense) == 1
	assert max_index(dense) == 2
	lo, hi := minmax(dense)
	assert lo == -1.0 && hi == 7.0
	lo_at, hi_at := minmax_index(dense)
	assert lo_at == 1 && hi_at == 2
	// Transposed view reads elements in logical order [3, -1, -1, 2, 7, 0.5, 7, 4].
	assert min(strided) == -1.0
	assert max(strided) == 7.0
	assert min_index(strided) == 1
	assert max_index(strided) == 4
	s_lo_at, s_hi_at := minmax_index(strided)
	assert s_lo_at == 1 && s_hi_at == 4
	// First NaN wins for every reduction, wherever it sits.
	for nan_at in [0, 3, 7] {
		mut with_nan := data.clone()
		with_nan[nan_at] = math.nan()
		t := vtl.from_array[f64](with_nan, [8])!
		assert math.is_nan(min(t))
		assert math.is_nan(max(t))
		assert min_index(t) == nan_at
		assert max_index(t) == nan_at
		n_lo_at, n_hi_at := minmax_index(t)
		assert n_lo_at == nan_at && n_hi_at == nan_at
	}
	ints := vtl.from_1d[int]([4, -9, 4, 12, 12, -9])!
	assert min_index(ints) == 1
	assert max_index(ints) == 3
	i_lo, i_hi := minmax(ints)
	assert i_lo == -9 && i_hi == 12
}
