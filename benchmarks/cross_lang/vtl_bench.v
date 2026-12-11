// Reproducible VTL cross-language benchmark driver.
// Compile with:
//   v -prod -no-prod-options -cflags -O3 -cflags -fno-lto -cflags "-march=native" -o /tmp/vtl_bench ./vtl/benchmarks/cross_lang/vtl_bench.v
module main

import os
import time
import vtl
import vtl.autograd
import vtl.la as vtl_la
import vtl.nn.internal
import vtl.nn.layers
import vtl.nn.models

struct BenchResult {
	name     string
	shape    string
	mean_ms  f64
	min_ms   f64
	metric   f64
	unit     string
	checksum f64
}

fn compute_stats(samples []f64) (f64, f64) {
	mut sum := 0.0
	mut mn := samples[0]
	for s in samples {
		sum += s
		if s < mn {
			mn = s
		}
	}
	return sum / f64(samples.len), mn
}

fn print_json_result(r BenchResult) {
	println('{"name":"${r.name}","shape":"${r.shape}","mean_ms":${r.mean_ms:.6f},"min_ms":${r.min_ms:.6f},"metric":${r.metric:.6f},"unit":"${r.unit}","checksum":${r.checksum:.6f}}')
}

fn fill_mat_f32(n int, mul_a int, mul_b int, mod_v int) []f32 {
	mut vals := []f32{len: n * n}
	for i in 0 .. n {
		for j in 0 .. n {
			vals[i * n + j] = f32((i * mul_a + j * mul_b) % mod_v + 1) / f32(mod_v)
		}
	}
	return vals
}

fn bench_la_matmul_f32(n int, warmups int, iters int) !BenchResult {
	a := vtl.from_array(fill_mat_f32(n, 17, 13, 997), [n, n])!
	b := vtl.from_array(fill_mat_f32(n, 7, 19, 991), [n, n])!
	for _ in 0 .. warmups {
		_ := vtl_la.matmul[f32](a, b)!
	}
	mut samples := []f64{len: iters}
	mut chk := 0.0
	for i in 0 .. iters {
		t0 := time.sys_mono_now()
		res := vtl_la.matmul[f32](a, b)!
		samples[i] = f64(time.sys_mono_now() - t0) / 1_000_000.0
		chk += f64(res.get_nth[f32](0)) + f64(res.get_nth[f32](n * n / 2 + n / 2))
	}
	mean_ms, min_ms := compute_stats(samples)
	gflops := (2.0 * f64(n) * f64(n) * f64(n)) / (mean_ms * 1e6)
	return BenchResult{
		name:     'la_matmul_f32_${n}'
		shape:    '${n}x${n}'
		mean_ms:  mean_ms
		min_ms:   min_ms
		metric:   gflops
		unit:     'GFLOP/s'
		checksum: chk
	}
}

fn bench_autograd_matmul_f32(n int, with_backward bool, warmups int, iters int) !BenchResult {
	a_raw := vtl.from_array(fill_mat_f32(n, 17, 13, 997), [n, n])!
	b_raw := vtl.from_array(fill_mat_f32(n, 7, 19, 991), [n, n])!
	ctx := autograd.ctx[f32]()
	mut a := ctx.variable(a_raw, requires_grad: with_backward)
	mut b := ctx.variable(b_raw, requires_grad: with_backward)
	for _ in 0 .. warmups {
		mut out := a.matmul(b)!
		if with_backward {
			out.backprop()!
			a.grad = vtl.zeros_like[f32](a.value)
			b.grad = vtl.zeros_like[f32](b.value)
		}
	}
	mut samples := []f64{len: iters}
	mut chk := 0.0
	for i in 0 .. iters {
		t0 := time.sys_mono_now()
		mut out := a.matmul(b)!
		if with_backward {
			out.backprop()!
		}
		samples[i] = f64(time.sys_mono_now() - t0) / 1_000_000.0
		chk += f64(out.value.get_nth[f32](0)) + f64(out.value.get_nth[f32](n * n / 2 + n / 2))
		if with_backward {
			chk += f64(a.grad.get_nth[f32](0)) + f64(b.grad.get_nth[f32](0))
			a.grad = vtl.zeros_like[f32](a.value)
			b.grad = vtl.zeros_like[f32](b.value)
		}
	}
	mean_ms, min_ms := compute_stats(samples)
	flop_mult := if with_backward { 6.0 } else { 2.0 }
	gflops := (flop_mult * f64(n) * f64(n) * f64(n)) / (mean_ms * 1e6)
	label := if with_backward {
		'autograd_matmul_fwdbwd_f32_${n}'
	} else {
		'autograd_matmul_fwd_f32_${n}'
	}
	return BenchResult{
		name:     label
		shape:    '${n}x${n}'
		mean_ms:  mean_ms
		min_ms:   min_ms
		metric:   gflops
		unit:     'GFLOP/s'
		checksum: chk
	}
}

// Baseline 7-deep scalar Conv2D loop (pre-optimization reference).
@[direct_array_access]
fn conv2d_f32_scalar_baseline(input &vtl.Tensor[f32], weight &vtl.Tensor[f32], bias &vtl.Tensor[f32], pad int) !&vtl.Tensor[f32] {
	batch := input.shape[0]
	in_ch := input.shape[1]
	in_h := input.shape[2]
	in_w := input.shape[3]
	out_ch := weight.shape[0]
	k_h := weight.shape[2]
	k_w := weight.shape[3]
	out_h := in_h + 2 * pad - k_h + 1
	out_w := in_w + 2 * pad - k_w + 1
	input_data := input.data.data
	weight_data := weight.data.data
	bias_data := bias.data.data
	mut output := vtl.zeros[f32]([batch, out_ch, out_h, out_w])
	for b in 0 .. batch {
		for oc in 0 .. out_ch {
			for oh in 0 .. out_h {
				for ow in 0 .. out_w {
					mut sum := f32(0)
					for ic in 0 .. in_ch {
						for kh in 0 .. k_h {
							ih := oh - pad + kh
							if ih < 0 || ih >= in_h {
								continue
							}
							for kw in 0 .. k_w {
								iw := ow - pad + kw
								if iw >= 0 && iw < in_w {
									input_index := ((b * in_ch + ic) * in_h + ih) * in_w + iw
									weight_index := ((oc * in_ch + ic) * k_h + kh) * k_w + kw
									sum += input_data[input_index] * weight_data[weight_index]
								}
							}
						}
					}
					output_index := ((b * out_ch + oc) * out_h + oh) * out_w + ow
					output.data.data[output_index] = sum + bias_data[oc]
				}
			}
		}
	}
	return output
}

fn bench_conv2d_f32(use_scalar_before bool, warmups int, iters int) !BenchResult {
	batch := 4
	in_ch := 32
	out_ch := 64
	h := 28
	w := 28
	k := 3
	mut in_vals := []f32{len: batch * in_ch * h * w}
	for i in 0 .. in_vals.len {
		in_vals[i] = f32((i * 13) % 101 - 50) / 101.0
	}
	mut w_vals := []f32{len: out_ch * in_ch * k * k}
	for i in 0 .. w_vals.len {
		w_vals[i] = f32((i * 7) % 37 - 18) / 37.0
	}
	mut b_vals := []f32{len: out_ch}
	for i in 0 .. out_ch {
		b_vals[i] = f32(i + 1) / 64.0
	}
	input := vtl.from_array(in_vals, [batch, in_ch, h, w])!
	weight := vtl.from_array(w_vals, [out_ch, in_ch, k, k])!
	bias := vtl.from_array(b_vals, [1, out_ch])!
	cfg := internal.Conv2DConfig{
		padding:  [1, 1]
		stride:   [1, 1]
		dilation: [1, 1]
		groups:   1
	}
	for _ in 0 .. warmups {
		if use_scalar_before {
			_ := conv2d_f32_scalar_baseline(input, weight, bias, 1)!
		} else {
			_ := internal.conv2d_forward_cpu_f32(input, weight, bias, [k, k], cfg)!
		}
	}
	mut samples := []f64{len: iters}
	mut chk := 0.0
	for i in 0 .. iters {
		t0 := time.sys_mono_now()
		out := if use_scalar_before {
			conv2d_f32_scalar_baseline(input, weight, bias, 1)!
		} else {
			internal.conv2d_forward_cpu_f32(input, weight, bias, [k, k], cfg)!
		}
		samples[i] = f64(time.sys_mono_now() - t0) / 1_000_000.0
		if i == 0 {
			for v in out.data.data {
				chk += f64(v)
			}
		}
	}
	mean_ms, min_ms := compute_stats(samples)
	flops := 2.0 * f64(batch) * f64(out_ch) * f64(h) * f64(w) * f64(in_ch) * f64(k) * f64(k)
	gflops := flops / (mean_ms * 1e6)
	name := if use_scalar_before { 'conv2d_f32_scalar_before' } else { 'conv2d_f32_im2col_gemm' }
	return BenchResult{
		name:     name
		shape:    '4x32x28x28*64x32x3x3'
		mean_ms:  mean_ms
		min_ms:   min_ms
		metric:   gflops
		unit:     'GFLOP/s'
		checksum: chk
	}
}

fn bench_rms_norm_f32(warmups int, iters int) !BenchResult {
	shape := [1, 8, 256, 64]
	total := 1 * 8 * 256 * 64
	mut vals := []f32{len: total}
	for i in 0 .. total {
		vals[i] = f32((i * 19) % 43 - 21) / 21.0
	}
	mut w_vals := []f32{len: 64}
	for i in 0 .. 64 {
		w_vals[i] = 0.5 + f32(i) / 64.0
	}
	x := vtl.from_array(vals, shape)!
	w := vtl.from_array(w_vals, [64])!
	for _ in 0 .. warmups {
		_ := internal.rms_norm_forward[f32](x, w, [64], 1e-5)!
	}
	mut samples := []f64{len: iters}
	mut chk := 0.0
	for i in 0 .. iters {
		t0 := time.sys_mono_now()
		out := internal.rms_norm_forward[f32](x, w, [64], 1e-5)!
		samples[i] = f64(time.sys_mono_now() - t0) / 1_000_000.0
		if i == 0 {
			for v in out.data.data {
				chk += f64(v)
			}
		}
	}
	mean_ms, min_ms := compute_stats(samples)
	gb_s := (2.0 * f64(total) * 4.0) / (mean_ms * 1e6)
	return BenchResult{
		name:     'rms_norm_f32'
		shape:    '1x8x256x64'
		mean_ms:  mean_ms
		min_ms:   min_ms
		metric:   gb_s
		unit:     'GB/s'
		checksum: chk
	}
}

fn bench_softmax_f32(warmups int, iters int) !BenchResult {
	shape := [1, 8, 256, 64]
	total := 1 * 8 * 256 * 64
	mut vals := []f32{len: total}
	for i in 0 .. total {
		vals[i] = f32((i * 17) % 37 - 18) / 18.0
	}
	x := vtl.from_array(vals, shape)!
	for _ in 0 .. warmups {
		_ := internal.softmax_forward[f32](x, -1)!
	}
	mut samples := []f64{len: iters}
	mut chk := 0.0
	for i in 0 .. iters {
		t0 := time.sys_mono_now()
		out := internal.softmax_forward[f32](x, -1)!
		samples[i] = f64(time.sys_mono_now() - t0) / 1_000_000.0
		if i == 0 {
			for v in out.data.data {
				chk += f64(v)
			}
		}
	}
	mean_ms, min_ms := compute_stats(samples)
	gb_s := (2.0 * f64(total) * 4.0) / (mean_ms * 1e6)
	return BenchResult{
		name:     'softmax_f32'
		shape:    '1x8x256x64'
		mean_ms:  mean_ms
		min_ms:   min_ms
		metric:   gb_s
		unit:     'GB/s'
		checksum: chk
	}
}

fn bench_tiled_sdpa_f32(warmups int, iters int) !BenchResult {
	b := 1
	h := 8
	s := 256
	d := 64
	total := b * h * s * d
	mut qv := []f32{len: total}
	mut kv := []f32{len: total}
	mut vv := []f32{len: total}
	for i in 0 .. total {
		qv[i] = f32((i * 13) % 31 - 15) / 15.0
		kv[i] = f32((i * 17) % 29 - 14) / 14.0
		vv[i] = f32((i * 23) % 37 - 18) / 18.0
	}
	q := vtl.from_array(qv, [b, h, s, d])!
	k := vtl.from_array(kv, [b, h, s, d])!
	v := vtl.from_array(vv, [b, h, s, d])!
	for _ in 0 .. warmups {
		_ := layers.tiled_sdpa_f32(q, k, v, causal: true, tile_q: 32, tile_kv: 32)!
	}
	mut samples := []f64{len: iters}
	mut chk := 0.0
	for i in 0 .. iters {
		t0 := time.sys_mono_now()
		out := layers.tiled_sdpa_f32(q, k, v, causal: true, tile_q: 32, tile_kv: 32)!
		samples[i] = f64(time.sys_mono_now() - t0) / 1_000_000.0
		if i == 0 {
			for val in out.data.data {
				chk += f64(val)
			}
		}
	}
	mean_ms, min_ms := compute_stats(samples)
	// Causal attention computes ~half of S^2: 2 * B * H * S^2 * D flops across QK^T and PV.
	flops := 2.0 * f64(b) * f64(h) * f64(s) * f64(s) * f64(d)
	gflops := flops / (mean_ms * 1e6)
	return BenchResult{
		name:     'tiled_causal_sdpa_f32'
		shape:    '1x8x256x64'
		mean_ms:  mean_ms
		min_ms:   min_ms
		metric:   gflops
		unit:     'GFLOP/s'
		checksum: chk
	}
}

fn bench_safetensors_io(warmups int, iters int) !(BenchResult, BenchResult) {
	rows := 4096
	cols := 4096
	n_elems := rows * cols
	mut vals := []f32{len: n_elems}
	for i in 0 .. n_elems {
		vals[i] = f32(i % 97) * 0.01
	}
	w := vtl.from_array(vals, [rows, cols])!
	tensors := {
		'model.weight': w
	}
	mb := f64(n_elems * 4) / (1024.0 * 1024.0)
	path := os.join_path(os.temp_dir(), 'vtl_safetensors_bench_${os.getpid()}.safetensors')
	defer {
		os.rm(path) or {}
	}
	for _ in 0 .. warmups {
		models.save_safetensors[f32](path, tensors)!
		_ := models.load_safetensors[f32](path)!
	}
	mut save_samples := []f64{len: iters}
	mut load_samples := []f64{len: iters}
	mut chk := 0.0
	for i in 0 .. iters {
		t0 := time.sys_mono_now()
		models.save_safetensors[f32](path, tensors)!
		save_samples[i] = f64(time.sys_mono_now() - t0) / 1_000_000.0

		t1 := time.sys_mono_now()
		loaded := models.load_safetensors[f32](path)!
		load_samples[i] = f64(time.sys_mono_now() - t1) / 1_000_000.0
		if i == 0 {
			lt := loaded['model.weight'] or { panic('missing model.weight') }
			chk = f64(lt.get_nth[f32](0)) + f64(lt.get_nth[f32](n_elems - 1))
		}
	}
	save_mean, save_min := compute_stats(save_samples)
	load_mean, load_min := compute_stats(load_samples)
	save_mbs := mb / (save_mean / 1000.0)
	load_mbs := mb / (load_mean / 1000.0)
	return BenchResult{
		name:     'safetensors_save_f32_64mib'
		shape:    '4096x4096'
		mean_ms:  save_mean
		min_ms:   save_min
		metric:   save_mbs
		unit:     'MB/s'
		checksum: chk
	}, BenchResult{
		name:     'safetensors_load_f32_64mib'
		shape:    '4096x4096'
		mean_ms:  load_mean
		min_ms:   load_min
		metric:   load_mbs
		unit:     'MB/s'
		checksum: chk
	}
}

fn main() {
	results := [
		bench_la_matmul_f32(512, 3, 10)!,
		bench_la_matmul_f32(1024, 2, 5)!,
		bench_autograd_matmul_f32(512, false, 3, 10)!,
		bench_autograd_matmul_f32(512, true, 3, 10)!,
		bench_autograd_matmul_f32(1024, false, 2, 5)!,
		bench_autograd_matmul_f32(1024, true, 2, 5)!,
		bench_conv2d_f32(true, 1, 3)!,
		bench_conv2d_f32(false, 3, 10)!,
		bench_rms_norm_f32(5, 20)!,
		bench_softmax_f32(5, 20)!,
		bench_tiled_sdpa_f32(3, 10)!,
	]
	for r in results {
		print_json_result(r)
	}
	st_save, st_load := bench_safetensors_io(2, 5)!
	print_json_result(st_save)
	print_json_result(st_load)
}
