// End-to-end VTL baselines matched to pytorch_pair_baseline.py.
// Compile with -prod from ~/.vmodules, then run the binary.
module main

import os
import time
import vtl
import vtl.stats
import vtl.la as vtl_la
import vtl.autograd
import vtl.datasets
import vtl.nn.layers
import vtl.nn.loss
import vtl.nn.types
import vtl.benchmarks.util as bu

const warmup_runs = 3

const iterations = 10

fn main() {
	bu.print_header('VTL / PyTorch matched CPU benchmarks (f64)')
	backend := $if vsl_blas_cblas || vsl_blas_generic_cblas { 'CBLAS' } $else { 'pure-V' }
	println('vtl | device=cpu | dtype=float64 | backend=${backend} | VJOBS=${env_value('VJOBS')} | OPENBLAS_NUM_THREADS=${env_value('OPENBLAS_NUM_THREADS')} | warmup=${warmup_runs} | iterations=${iterations}')
	println('source | op | size | median_ms | stddev_ms | checksum')
	println('------+----+------+-----------+-----------+---------')
	for n in [100_000, 1_000_000] {
		tensor := vtl.from_array(vector_values(n), [n])!
		bench_stat('sum', n, tensor, false)
		bench_stat('mean', n, tensor, true)
		bench_tanh(n, tensor)
	}
	for n in [128, 256, 512] {
		bench_gemm(n)!
	}
	for batch in [32, 64] {
		bench_train_step(batch)!
	}
	bench_dataload(false)!
	bench_dataload(true)!
	println('\nPyTorch reference: python3 pytorch_pair_baseline.py all')
}

fn env_value(name string) string {
	return os.getenv_opt(name) or { 'unset' }
}

fn vector_values(n int) []f64 {
	mut values := []f64{len: n}
	for i in 0 .. n {
		values[i] = f64(i % 1000 + 1) / 1000.0
	}
	return values
}

// median_time_ms returns the middle value of a copy of the samples.
fn median_time_ms(samples []f64) f64 {
	mut sorted := samples.clone()
	sorted.sort()
	mid := sorted.len / 2
	if sorted.len % 2 == 0 {
		return (sorted[mid - 1] + sorted[mid]) / 2.0
	}
	return sorted[mid]
}

fn bench_stat(op string, n int, tensor &vtl.Tensor[f64], use_mean bool) {
	for _ in 0 .. warmup_runs {
		if use_mean {
			_ = stats.mean(tensor)
		} else {
			_ = stats.sum(tensor)
		}
	}
	mut samples := []f64{len: iterations}
	mut checksum := 0.0
	for i in 0 .. iterations {
		started := time.sys_mono_now()
		result := if use_mean { stats.mean(tensor) } else { stats.sum(tensor) }
		samples[i] = f64(time.sys_mono_now() - started) / 1_000_000.0
		checksum += result
	}
	median := median_time_ms(samples)
	stddev := bu.stddev_time_ms(samples, bu.mean_time_ms(mut samples))
	println('vtl | ${op} | ${n} | ${median:.4f} | ${stddev:.4f} | ${checksum:.4f}')
}

fn bench_tanh(n int, tensor &vtl.Tensor[f64]) {
	for _ in 0 .. warmup_runs {
		_ = vtl.tanh_promoted[f64, f64](tensor) or { panic(err) }
	}
	mut samples := []f64{len: iterations}
	mut checksum := 0.0
	for i in 0 .. iterations {
		started := time.sys_mono_now()
		result := vtl.tanh_promoted[f64, f64](tensor) or { panic(err) }
		samples[i] = f64(time.sys_mono_now() - started) / 1_000_000.0
		checksum += result.get_nth[f64](n / 2)
	}
	median := median_time_ms(samples)
	stddev := bu.stddev_time_ms(samples, bu.mean_time_ms(mut samples))
	println('vtl | tanh | ${n} | ${median:.4f} | ${stddev:.4f} | ${checksum:.4f}')
}

fn bench_gemm(n int) ! {
	mut a_values := []f64{len: n * n}
	mut b_values := []f64{len: n * n}
	for i in 0 .. n {
		for j in 0 .. n {
			a_values[i * n + j] = f64((i * 17 + j * 13) % 997 + 1) / 997.0
			b_values[i * n + j] = f64((i * 7 + j * 19) % 991 + 1) / 991.0
		}
	}
	a := vtl.from_array(a_values, [n, n])!
	b := vtl.from_array(b_values, [n, n])!
	for _ in 0 .. warmup_runs {
		_ = vtl_la.matmul[f64](a, b)!
	}
	mut samples := []f64{len: iterations}
	mut checksum := 0.0
	for i in 0 .. iterations {
		started := time.sys_mono_now()
		result := vtl_la.matmul[f64](a, b)!
		samples[i] = f64(time.sys_mono_now() - started) / 1_000_000.0
		checksum += result.get_nth[f64](n * n / 2 + n / 2)
	}
	median := median_time_ms(samples)
	stddev := bu.stddev_time_ms(samples, bu.mean_time_ms(mut samples))
	println('vtl | gemm | ${n}x${n} | ${median:.4f} | ${stddev:.4f} | ${checksum:.6f}')
}

// Training-step workload: forward + MSE loss + backward of a 128-64-64-32 ReLU
// MLP (f64, no optimizer update). Weights, inputs and targets are deterministic
// closed-form patterns shared with pytorch_pair_baseline.py so that the loss and
// gradient checksums are comparable across libraries.
const mlp_dims = [128, 64, 64, 32]

fn mlp_weight(out int, inp int) []f64 {
	mut values := []f64{len: out * inp}
	for o in 0 .. out {
		for i in 0 .. inp {
			values[o * inp + i] = f64((o * 13 + i * 7) % 101 - 50) / 500.0
		}
	}
	return values
}

fn mlp_bias(out int) []f64 {
	mut values := []f64{len: out}
	for o in 0 .. out {
		values[o] = f64(o % 7 - 3) / 100.0
	}
	return values
}

fn mlp_linear(ctx &autograd.Context[f64], idx int) !&layers.LinearLayer[f64] {
	inp := mlp_dims[idx]
	out := mlp_dims[idx + 1]
	weights := ctx.variable(vtl.from_array(mlp_weight(out, inp), [out, inp])!)
	bias := ctx.variable(vtl.from_array(mlp_bias(out), [1, out])!)
	return &layers.LinearLayer[f64]{
		weights: weights
		bias:    bias
	}
}

fn zero_grad(mut variable autograd.Variable[f64]) {
	mut gradient := variable.grad
	gradient.fill(0.0)
}

fn grad_checksum(variable &autograd.Variable[f64]) f64 {
	mut total := 0.0
	for i in 0 .. variable.grad.size {
		total += variable.grad.get_nth(i)
	}
	return total
}

fn bench_train_step(batch int) ! {
	ctx := autograd.ctx[f64]()
	objective := loss.mse_loss[f64]()
	first := mlp_linear(ctx, 0)!
	second := mlp_linear(ctx, 1)!
	third := mlp_linear(ctx, 2)!
	relu1 := layers.relu_layer[f64](ctx, [mlp_dims[1]])
	relu2 := layers.relu_layer[f64](ctx, [mlp_dims[2]])
	mut x_values := []f64{len: batch * mlp_dims[0]}
	for b in 0 .. batch {
		for i in 0 .. mlp_dims[0] {
			x_values[b * mlp_dims[0] + i] = f64((b * 3 + i * 5) % 17) / 17.0
		}
	}
	mut y_values := []f64{len: batch * mlp_dims[3]}
	for b in 0 .. batch {
		for o in 0 .. mlp_dims[3] {
			y_values[b * mlp_dims[3] + o] = f64((b + o) % 5) / 5.0
		}
	}
	x := ctx.variable(vtl.from_array(x_values, [batch, mlp_dims[0]])!)
	target := vtl.from_array(y_values, [batch, mlp_dims[3]])!
	mut loss_value := 0.0
	for _ in 0 .. warmup_runs {
		loss_value = train_step(first, second, third, relu1, relu2, objective, x, target)!
	}
	mut samples := []f64{len: iterations}
	for i in 0 .. iterations {
		started := time.sys_mono_now()
		loss_value = train_step(first, second, third, relu1, relu2, objective, x, target)!
		samples[i] = f64(time.sys_mono_now() - started) / 1_000_000.0
	}
	// Checksum: loss + sum of the first-layer weight gradient + last-layer bias gradient.
	checksum := loss_value + grad_checksum(first.weights) + grad_checksum(third.bias)
	median := median_time_ms(samples)
	stddev := bu.stddev_time_ms(samples, bu.mean_time_ms(mut samples))
	println('vtl | mlp_train_step | ${batch}x128-64-64-32 | ${median:.4f} | ${stddev:.4f} | ${checksum:.6f}')
}

fn train_step(first &layers.LinearLayer[f64], second &layers.LinearLayer[f64], third &layers.LinearLayer[f64], relu1 types.Layer[f64], relu2 types.Layer[f64], objective types.Loss[f64], x &autograd.Variable[f64], target &vtl.Tensor[f64]) !f64 {
	mut first_weights := first.weights
	mut first_bias := first.bias
	mut second_weights := second.weights
	mut second_bias := second.bias
	mut third_weights := third.weights
	mut third_bias := third.bias
	zero_grad(mut first_weights)
	zero_grad(mut first_bias)
	zero_grad(mut second_weights)
	zero_grad(mut second_bias)
	zero_grad(mut third_weights)
	zero_grad(mut third_bias)
	hidden1 := relu1.forward(first.forward(x)!)!
	hidden2 := relu2.forward(second.forward(hidden1)!)!
	prediction := third.forward(hidden2)!
	mut loss_result := objective.loss(prediction, target)!
	loss_result.backprop()!
	return loss_result.value.get_nth(0)
}

// Data-loading workload: one epoch over a [16384, 64] f64 dataset in batches
// of 256. Sequential batches are zero-copy views in VTL and PyTorch; permuted
// batches use the deterministic order (j * 7919) % 16384 and gather a copy.
// Only batch production is timed; the checksum (first and last element of each
// batch) is computed outside the timed region.
const dl_samples = 16384
const dl_features = 64
const dl_batch = 256

fn bench_dataload(permuted bool) ! {
	mut values := []f64{len: dl_samples * dl_features}
	for i in 0 .. dl_samples {
		for k in 0 .. dl_features {
			values[i * dl_features + k] = f64((i * 31 + k * 17) % 1009) / 1009.0
		}
	}
	dataset := vtl.from_array(values, [dl_samples, dl_features])!
	mut loader := datasets.new_data_loader[f64](dataset, datasets.DataLoaderConfig{
		batch_size: dl_batch
		shuffle:    false
		drop_last:  true
	})
	if permuted {
		mut order := []int{len: dl_samples}
		for j in 0 .. dl_samples {
			order[j] = (j * 7919) % dl_samples
		}
		loader.indices = order
	}
	batches := loader.len()
	for _ in 0 .. warmup_runs {
		for b in 0 .. batches {
			_ = loader.batch(b) or { return error('missing batch ${b}') }
		}
	}
	mut samples := []f64{len: iterations}
	for i in 0 .. iterations {
		started := time.sys_mono_now()
		for b in 0 .. batches {
			_ = loader.batch(b) or { return error('missing batch ${b}') }
		}
		samples[i] = f64(time.sys_mono_now() - started) / 1_000_000.0
	}
	mut checksum := 0.0
	for b in 0 .. batches {
		batch := loader.batch(b) or { return error('missing batch ${b}') }
		checksum += batch.get_nth(0) + batch.get_nth(batch.size - 1)
	}
	name := if permuted { 'dataload_permuted' } else { 'dataload_sequential' }
	median := median_time_ms(samples)
	stddev := bu.stddev_time_ms(samples, bu.mean_time_ms(mut samples))
	println('vtl | ${name} | ${dl_samples}x${dl_features} b${dl_batch} | ${median:.4f} | ${stddev:.4f} | ${checksum:.6f}')
}
