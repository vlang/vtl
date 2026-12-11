module internal

import vsl.blas
import vtl

// conv2d_forward_cpu_f32 uses im2col + packed AVX2 sgemm for contiguous standard
// Conv2D (groups == 1), direct indexing for grouped contiguous tensors, and
// preserves the stride-aware reference path for views.
pub fn conv2d_forward_cpu_f32(input &vtl.Tensor[f32],
	weight &vtl.Tensor[f32],
	bias &vtl.Tensor[f32],
	kernel_size []int,
	config Conv2DConfig) !&vtl.Tensor[f32] {
	validate_conv2d(input, weight, bias, kernel_size, config)!
	if input.is_row_major_contiguous() && input.data.data.len == input.size
		&& weight.is_row_major_contiguous() && weight.data.data.len == weight.size
		&& bias.is_row_major_contiguous() && bias.data.data.len == bias.size {
		if config.groups == 1 {
			return conv2d_forward_cpu_f32_im2col_blas(input, weight, bias, kernel_size,
				config)
		}
		return conv2d_forward_cpu_f32_contiguous(input, weight, bias, kernel_size, config)
	}
	return conv2d_forward_cpu_f32_reference(input, weight, bias, kernel_size, config)
}

// im2col_f32 extracts patches from sample b of NCHW input_data into row-major
// [in_ch * k_h * k_w, out_h * out_w] col buffer for BLAS GEMM.
@[direct_array_access]
fn im2col_f32(input_data []f32, b int, in_ch int, in_h int, in_w int, k_h int, k_w int, pad_h int, pad_w int, stride_h int, stride_w int, dil_h int, dil_w int, out_h int, out_w int, mut col []f32) {
	n_spatial := out_h * out_w
	in_sample_offset := b * in_ch * in_h * in_w
	unit_w := stride_w == 1 && dil_w == 1
	for ic in 0 .. in_ch {
		in_ch_offset := in_sample_offset + ic * in_h * in_w
		for kh in 0 .. k_h {
			for kw in 0 .. k_w {
				col_row_offset := ((ic * k_h + kh) * k_w + kw) * n_spatial
				for oh in 0 .. out_h {
					ih := oh * stride_h - pad_h + kh * dil_h
					out_row_offset := col_row_offset + oh * out_w
					if ih < 0 || ih >= in_h {
						for ow in 0 .. out_w {
							col[out_row_offset + ow] = 0
						}
						continue
					}
					in_row_offset := in_ch_offset + ih * in_w
					if unit_w {
						shift := kw - pad_w
						ow_start := if -shift > 0 { -shift } else { 0 }
						ow_end_raw := in_w - shift
						ow_end := if ow_end_raw < out_w { ow_end_raw } else { out_w }
						for ow in 0 .. ow_start {
							col[out_row_offset + ow] = 0
						}
						for ow in ow_start .. ow_end {
							col[out_row_offset + ow] = input_data[in_row_offset + ow + shift]
						}
						start_tail := if ow_end > ow_start { ow_end } else { ow_start }
						for ow in start_tail .. out_w {
							col[out_row_offset + ow] = 0
						}
					} else {
						for ow in 0 .. out_w {
							iw := ow * stride_w - pad_w + kw * dil_w
							if iw >= 0 && iw < in_w {
								col[out_row_offset + ow] = input_data[in_row_offset + iw]
							} else {
								col[out_row_offset + ow] = 0
							}
						}
					}
				}
			}
		}
	}
}

@[direct_array_access]
fn conv2d_forward_cpu_f32_im2col_blas(input &vtl.Tensor[f32], weight &vtl.Tensor[f32],
	bias &vtl.Tensor[f32], kernel_size []int, config Conv2DConfig) !&vtl.Tensor[f32] {
	batch := input.shape[0]
	in_ch := input.shape[1]
	in_h := input.shape[2]
	in_w := input.shape[3]
	out_ch := weight.shape[0]
	k_h := kernel_size[0]
	k_w := kernel_size[1]
	pad_h := config.padding[0]
	pad_w := config.padding[1]
	stride_h := config.stride[0]
	stride_w := config.stride[1]
	dil_h := config.dilation[0]
	dil_w := config.dilation[1]
	out_h := (in_h + 2 * pad_h - dil_h * (k_h - 1) - 1) / stride_h + 1
	out_w := (in_w + 2 * pad_w - dil_w * (k_w - 1) - 1) / stride_w + 1
	k_col := in_ch * k_h * k_w
	n_spatial := out_h * out_w
	input_data := input.data.data
	weight_data := weight.data.data
	bias_data := bias.data.data
	mut output := vtl.empty[f32]([batch, out_ch, out_h, out_w], memory: .row_major)
	is_1x1_direct := k_h == 1 && k_w == 1 && pad_h == 0 && pad_w == 0 && stride_h == 1
		&& stride_w == 1
	mut col := if is_1x1_direct { []f32{} } else { []f32{len: k_col * n_spatial} }
	in_sample_size := in_ch * in_h * in_w
	out_sample_size := out_ch * n_spatial
	for b in 0 .. batch {
		out_start := b * out_sample_size
		out_end := out_start + out_sample_size
		if is_1x1_direct {
			in_start := b * in_sample_size
			blas.sgemm(.no_trans, .no_trans, out_ch, n_spatial, k_col, f32(1.0), weight_data,
				k_col, input_data[in_start..in_start + in_sample_size], n_spatial, f32(0.0), mut
				output.data.data[out_start..out_end], n_spatial)
		} else {
			im2col_f32(input_data, b, in_ch, in_h, in_w, k_h, k_w, pad_h, pad_w, stride_h,
				stride_w, dil_h, dil_w, out_h, out_w, mut col)
			blas.sgemm(.no_trans, .no_trans, out_ch, n_spatial, k_col, f32(1.0), weight_data,
				k_col, col, n_spatial, f32(0.0), mut output.data.data[out_start..out_end],
				n_spatial)
		}
		for oc in 0 .. out_ch {
			bv := bias_data[oc]
			row_start := out_start + oc * n_spatial
			for i in 0 .. n_spatial {
				output.data.data[row_start + i] += bv
			}
		}
	}
	return output
}

// conv2d_forward_cpu_f32_contiguous avoids allocating index arrays for each
// input, weight, and output access in compact NCHW/OIHW tensors.
@[direct_array_access]
fn conv2d_forward_cpu_f32_contiguous(input &vtl.Tensor[f32], weight &vtl.Tensor[f32],
	bias &vtl.Tensor[f32], kernel_size []int, config Conv2DConfig) !&vtl.Tensor[f32] {
	batch := input.shape[0]
	in_ch := input.shape[1]
	in_h := input.shape[2]
	in_w := input.shape[3]
	out_ch := weight.shape[0]
	k_h := kernel_size[0]
	k_w := kernel_size[1]
	pad_h := config.padding[0]
	pad_w := config.padding[1]
	stride_h := config.stride[0]
	stride_w := config.stride[1]
	dil_h := config.dilation[0]
	dil_w := config.dilation[1]
	groups := config.groups
	out_h := (in_h + 2 * pad_h - dil_h * (k_h - 1) - 1) / stride_h + 1
	out_w := (in_w + 2 * pad_w - dil_w * (k_w - 1) - 1) / stride_w + 1
	g_in_ch := in_ch / groups
	g_out_ch := out_ch / groups
	input_data := input.data.data
	weight_data := weight.data.data
	bias_data := bias.data.data
	mut output := vtl.zeros[f32]([batch, out_ch, out_h, out_w])
	for b in 0 .. batch {
		for g in 0 .. groups {
			for oc in 0 .. g_out_ch {
				global_oc := g * g_out_ch + oc
				for oh in 0 .. out_h {
					for ow in 0 .. out_w {
						mut sum := f32(0)
						for ic in 0 .. g_in_ch {
							input_channel := g * g_in_ch + ic
							for kh in 0 .. k_h {
								ih := oh * stride_h - pad_h + kh * dil_h
								if ih < 0 || ih >= in_h {
									continue
								}
								for kw in 0 .. k_w {
									iw := ow * stride_w - pad_w + kw * dil_w
									if iw >= 0 && iw < in_w {
										input_index := ((b * in_ch + input_channel) * in_h + ih) * in_w + iw
										weight_index := ((global_oc * g_in_ch + ic) * k_h + kh) * k_w + kw
										sum += input_data[input_index] * weight_data[weight_index]
									}
								}
							}
						}
						output_index := ((b * out_ch + global_oc) * out_h + oh) * out_w + ow
						output.data.data[output_index] = sum + bias_data[global_oc]
					}
				}
			}
		}
	}
	return output
}

// conv2d_forward_cpu_f32_reference is the stride-aware implementation.
fn conv2d_forward_cpu_f32_reference(input &vtl.Tensor[f32], weight &vtl.Tensor[f32],
	bias &vtl.Tensor[f32], kernel_size []int, config Conv2DConfig) !&vtl.Tensor[f32] {
	batch := input.shape[0]
	in_ch := input.shape[1]
	in_h := input.shape[2]
	in_w := input.shape[3]
	out_ch := weight.shape[0]
	k_h := kernel_size[0]
	k_w := kernel_size[1]
	pad_h := config.padding[0]
	pad_w := config.padding[1]
	stride_h := config.stride[0]
	stride_w := config.stride[1]
	dil_h := config.dilation[0]
	dil_w := config.dilation[1]
	groups := config.groups

	out_h := (in_h + 2 * pad_h - dil_h * (k_h - 1) - 1) / stride_h + 1
	out_w := (in_w + 2 * pad_w - dil_w * (k_w - 1) - 1) / stride_w + 1

	mut output := vtl.zeros[f32]([batch, out_ch, out_h, out_w])

	for b in 0 .. batch {
		for g in 0 .. groups {
			g_in_ch := in_ch / groups
			g_out_ch := out_ch / groups
			for oc in 0 .. g_out_ch {
				global_oc := g * g_out_ch + oc
				for oh in 0 .. out_h {
					for ow in 0 .. out_w {
						mut sum := f32(0)
						for ic in 0 .. g_in_ch {
							for kh in 0 .. k_h {
								for kw in 0 .. k_w {
									ih := oh * stride_h - pad_h + kh * dil_h
									iw := ow * stride_w - pad_w + kw * dil_w
									if ih >= 0 && ih < in_h && iw >= 0 && iw < in_w {
										sum += input.get([b, g * g_in_ch + ic, ih, iw]) * weight.get([
											global_oc,
											ic,
											kh,
											kw,
										])
									}
								}
							}
						}
						output.set([b, global_oc, oh, ow], sum + bias.get([0, global_oc]))
					}
				}
			}
		}
	}
	return output
}
