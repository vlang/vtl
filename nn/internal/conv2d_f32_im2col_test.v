module internal

import math
import vtl

fn check_conv2d_f32_case(input_shape []int, weight_shape []int, kernel_size []int, config Conv2DConfig) ! {
	mut input_vals := []f32{len: input_shape[0] * input_shape[1] * input_shape[2] * input_shape[3]}
	for i in 0 .. input_vals.len {
		input_vals[i] = f32((i * 17) % 41 - 20) / 19.0
	}
	mut weight_vals := []f32{len: weight_shape[0] * weight_shape[1] * weight_shape[2] * weight_shape[3]}
	for i in 0 .. weight_vals.len {
		weight_vals[i] = f32((i * 11) % 31 - 15) / 17.0
	}
	mut bias_vals := []f32{len: weight_shape[0]}
	for i in 0 .. bias_vals.len {
		bias_vals[i] = f32(i + 1) * 0.125
	}
	input := vtl.from_array(input_vals, input_shape)!
	weight := vtl.from_array(weight_vals, weight_shape)!
	bias := vtl.from_array(bias_vals, [1, weight_shape[0]])!

	fast_out := conv2d_forward_cpu_f32(input, weight, bias, kernel_size, config)!
	ref_out := conv2d_forward_cpu_f32_reference(input, weight, bias, kernel_size, config)!
	assert fast_out.shape == ref_out.shape
	for i in 0 .. fast_out.size {
		assert math.abs(f64(fast_out.get_nth(i) - ref_out.get_nth(i))) < 1e-5
	}

	mut grad_vals := []f32{len: fast_out.size}
	for i in 0 .. grad_vals.len {
		grad_vals[i] = f32((i * 13) % 29 - 14) / 13.0
	}
	grad_out := vtl.from_array(grad_vals, fast_out.shape)!
	fast_bwd := conv2d_backward_cpu_f32(grad_out, input, weight, bias, kernel_size, config)!
	ref_bwd := conv2d_backward_cpu_f32_reference(grad_out, input, weight, bias, kernel_size,
		config)!
	assert fast_bwd.len == 3
	for idx in 0 .. 3 {
		assert fast_bwd[idx].shape == ref_bwd[idx].shape
		for i in 0 .. fast_bwd[idx].size {
			assert math.abs(f64(fast_bwd[idx].get_nth(i) - ref_bwd[idx].get_nth(i))) < 1e-4
		}
	}
}

fn test_conv2d_f32_im2col_standard_padded_strided() ! {
	check_conv2d_f32_case([2, 3, 7, 8], [5, 3, 3, 3], [3, 3], Conv2DConfig{
		padding:  [1, 1]
		stride:   [1, 1]
		dilation: [1, 1]
		groups:   1
	})!
}

fn test_conv2d_f32_im2col_strided_dilated_asymmetric() ! {
	check_conv2d_f32_case([2, 4, 9, 11], [6, 4, 2, 3], [2, 3], Conv2DConfig{
		padding:  [1, 2]
		stride:   [2, 3]
		dilation: [2, 1]
		groups:   1
	})!
}

fn test_conv2d_f32_im2col_1x1_pointwise() ! {
	check_conv2d_f32_case([3, 8, 6, 5], [4, 8, 1, 1], [1, 1], Conv2DConfig{
		padding:  [0, 0]
		stride:   [1, 1]
		dilation: [1, 1]
		groups:   1
	})!
}

fn test_conv2d_f32_grouped_matches_reference() ! {
	check_conv2d_f32_case([2, 4, 6, 6], [6, 2, 3, 3], [3, 3], Conv2DConfig{
		padding:  [1, 1]
		stride:   [2, 2]
		dilation: [1, 1]
		groups:   2
	})!
}
