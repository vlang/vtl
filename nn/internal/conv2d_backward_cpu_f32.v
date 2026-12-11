module internal

import vsl.blas
import vtl

// conv2d_backward_cpu_f32 computes Conv2D gradients on CPU using im2col/col2im
// and packed AVX2 sgemm for contiguous groups == 1 tensors, and preserves the
// reference path for grouped or strided views.
pub fn conv2d_backward_cpu_f32(grad_out &vtl.Tensor[f32], input &vtl.Tensor[f32], weight &vtl.Tensor[f32],
	bias &vtl.Tensor[f32], kernel_size []int, config Conv2DConfig) ![]&vtl.Tensor[f32] {
	if config.groups == 1 && grad_out.shape.len == 4 && input.shape.len == 4
		&& weight.shape.len == 4 && bias.shape.len == 2 && kernel_size.len == 2
		&& config.padding.len == 2 && config.stride.len == 2 && config.dilation.len == 2
		&& grad_out.is_row_major_contiguous() && grad_out.data.data.len == grad_out.size
		&& input.is_row_major_contiguous() && input.data.data.len == input.size
		&& weight.is_row_major_contiguous() && weight.data.data.len == weight.size
		&& bias.is_row_major_contiguous() && bias.data.data.len == bias.size {
		return conv2d_backward_cpu_f32_im2col_blas(grad_out, input, weight, bias, kernel_size,
			config)
	}
	return conv2d_backward_cpu_f32_reference(grad_out, input, weight, bias, kernel_size, config)
}

@[direct_array_access]
fn col2im_f32(d_col []f32, b int, in_ch int, in_h int, in_w int, k_h int, k_w int, pad_h int, pad_w int, stride_h int, stride_w int, dil_h int, dil_w int, out_h int, out_w int, mut d_input_data []f32) {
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
					if ih < 0 || ih >= in_h {
						continue
					}
					in_row_offset := in_ch_offset + ih * in_w
					col_oh_offset := col_row_offset + oh * out_w
					if unit_w {
						shift := kw - pad_w
						ow_start := if -shift > 0 { -shift } else { 0 }
						ow_end_raw := in_w - shift
						ow_end := if ow_end_raw < out_w { ow_end_raw } else { out_w }
						for ow in ow_start .. ow_end {
							d_input_data[in_row_offset + ow + shift] += d_col[col_oh_offset + ow]
						}
					} else {
						for ow in 0 .. out_w {
							iw := ow * stride_w - pad_w + kw * dil_w
							if iw >= 0 && iw < in_w {
								d_input_data[in_row_offset + iw] += d_col[col_oh_offset + ow]
							}
						}
					}
				}
			}
		}
	}
}

@[direct_array_access]
fn conv2d_backward_cpu_f32_im2col_blas(grad_out &vtl.Tensor[f32], input &vtl.Tensor[f32], weight &vtl.Tensor[f32],
	bias &vtl.Tensor[f32], kernel_size []int, config Conv2DConfig) ![]&vtl.Tensor[f32] {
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
	out_h := grad_out.shape[2]
	out_w := grad_out.shape[3]
	k_col := in_ch * k_h * k_w
	n_spatial := out_h * out_w

	mut d_input := vtl.zeros_like[f32](input)
	mut d_weight := vtl.zeros_like[f32](weight)
	mut d_bias := vtl.zeros[f32]([1, out_ch])

	grad_out_data := grad_out.data.data
	input_data := input.data.data
	weight_data := weight.data.data
	is_1x1_direct := k_h == 1 && k_w == 1 && pad_h == 0 && pad_w == 0 && stride_h == 1
		&& stride_w == 1
	mut col := if is_1x1_direct { []f32{} } else { []f32{len: k_col * n_spatial} }
	mut d_col := if is_1x1_direct { []f32{} } else { []f32{len: k_col * n_spatial} }
	in_sample_size := in_ch * in_h * in_w
	go_sample_size := out_ch * n_spatial

	for b in 0 .. batch {
		go_start := b * go_sample_size
		go_b := grad_out_data[go_start..go_start + go_sample_size]
		for oc in 0 .. out_ch {
			mut sum := f32(0)
			row_off := oc * n_spatial
			for i in 0 .. n_spatial {
				sum += go_b[row_off + i]
			}
			d_bias.data.data[oc] += sum
		}
		beta := if b == 0 { f32(0.0) } else { f32(1.0) }
		if is_1x1_direct {
			in_start := b * in_sample_size
			in_b := input_data[in_start..in_start + in_sample_size]
			blas.sgemm(.no_trans, .trans, out_ch, k_col, n_spatial, f32(1.0), go_b, n_spatial,
				in_b, n_spatial, beta, mut d_weight.data.data, k_col)
			blas.sgemm(.trans, .no_trans, k_col, n_spatial, out_ch, f32(1.0), weight_data,
				k_col, go_b, n_spatial, f32(0.0), mut d_input.data.data[in_start..in_start +
					in_sample_size], n_spatial)
		} else {
			im2col_f32(input_data, b, in_ch, in_h, in_w, k_h, k_w, pad_h, pad_w, stride_h,
				stride_w, dil_h, dil_w, out_h, out_w, mut col)
			blas.sgemm(.no_trans, .trans, out_ch, k_col, n_spatial, f32(1.0), go_b, n_spatial,
				col, n_spatial, beta, mut d_weight.data.data, k_col)
			blas.sgemm(.trans, .no_trans, k_col, n_spatial, out_ch, f32(1.0), weight_data,
				k_col, go_b, n_spatial, f32(0.0), mut d_col, n_spatial)
			col2im_f32(d_col, b, in_ch, in_h, in_w, k_h, k_w, pad_h, pad_w, stride_h,
				stride_w, dil_h, dil_w, out_h, out_w, mut d_input.data.data)
		}
	}
	_ = bias
	return [d_input, d_weight, d_bias]
}

// conv2d_backward_cpu_f32_reference computes Conv2D gradients on CPU (reference).
fn conv2d_backward_cpu_f32_reference(grad_out &vtl.Tensor[f32], input &vtl.Tensor[f32], weight &vtl.Tensor[f32],
	bias &vtl.Tensor[f32], kernel_size []int, config Conv2DConfig) ![]&vtl.Tensor[f32] {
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

	out_h := grad_out.shape[2]
	out_w := grad_out.shape[3]

	mut d_input := vtl.zeros_like[f32](input)
	for b in 0 .. batch {
		for g in 0 .. groups {
			g_in_ch := in_ch / groups
			g_out_ch := out_ch / groups
			for oc in 0 .. g_out_ch {
				global_oc := g * g_out_ch + oc
				for oh in 0 .. out_h {
					for ow in 0 .. out_w {
						goh := grad_out.get([b, global_oc, oh, ow])
						for ic in 0 .. g_in_ch {
							for kh in 0 .. k_h {
								for kw in 0 .. k_w {
									ih := oh * stride_h - pad_h + kh * dil_h
									iw := ow * stride_w - pad_w + kw * dil_w
									if ih >= 0 && ih < in_h && iw >= 0 && iw < in_w {
										w_val := weight.get([global_oc, ic, kh, kw])
										d_input.set([b, g * g_in_ch + ic, ih, iw],

											d_input.get([b, g * g_in_ch + ic, ih, iw]) + goh * w_val)
									}
								}
							}
						}
					}
				}
			}
		}
	}

	mut d_weight := vtl.zeros_like[f32](weight)
	g_in_ch := in_ch / groups
	g_out_ch := out_ch / groups
	for oc in 0 .. out_ch {
		g := oc / g_out_ch
		for ic in 0 .. g_in_ch {
			input_channel := g * g_in_ch + ic
			for kh in 0 .. k_h {
				for kw in 0 .. k_w {
					mut sum := f32(0)
					for b in 0 .. batch {
						for oh in 0 .. out_h {
							for ow in 0 .. out_w {
								ih := oh * stride_h - pad_h + kh * dil_h
								iw := ow * stride_w - pad_w + kw * dil_w
								if ih >= 0 && ih < in_h && iw >= 0 && iw < in_w {
									sum += input.get([b, input_channel, ih, iw]) * grad_out.get([
										b,
										oc,
										oh,
										ow,
									])
								}
							}
						}
					}
					d_weight.set([oc, ic, kh, kw], sum)
				}
			}
		}
	}

	mut d_bias := vtl.zeros[f32]([1, out_ch])
	for oc in 0 .. out_ch {
		mut sum := f32(0)
		for b in 0 .. batch {
			for oh in 0 .. out_h {
				for ow in 0 .. out_w {
					sum += grad_out.get([b, oc, oh, ow])
				}
			}
		}
		d_bias.set([0, oc], sum)
	}
	_ = bias
	return [d_input, d_weight, d_bias]
}
