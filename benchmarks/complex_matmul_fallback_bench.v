// Complex matmul fallback benchmark: compares la.matmul (three real dgemms with
// guarded fallbacks) against the four-dgemm component-wise baseline this PR
// replaces. The `pure_real` case makes every imaginary output exactly zero,
// which is the batch-level fallback cliff reported in review 6105949257.
// Compile with `v -prod build benchmarks/complex_matmul_fallback_bench.v`.
module main

import math
import math.complex as vcomplex
import time
import vsl.blas
import vtl
import vtl.la as vtl_la

const warmup_runs = 1
const iterations = 3
const sizes = [256, 512]

fn main() {
	println('VTL complex128 matmul: three-product path vs four-dgemm baseline (CPU, pure-V BLAS)')
	println('case | n | baseline ms | la.matmul ms | speedup')
	for n in sizes {
		for case_name in ['general', 'pure_real'] {
			bench_case(n, case_name)!
		}
	}
}

fn make_values(n int, case_name string) []vcomplex.Complex {
	mut values := []vcomplex.Complex{len: n * n}
	for i in 0 .. n {
		for j in 0 .. n {
			re := f64((i * 17 + j * 13) % 61 + 1) / 61.0
			im := if case_name == 'pure_real' {
				0.0
			} else {
				f64((i * 7 + j * 19) % 53 + 1) / 53.0
			}
			values[i * n + j] = vcomplex.Complex{ re: re, im: im }
		}
	}
	return values
}

// four_product_baseline is the pre-PR complex matmul: four real dgemms.
fn four_product_baseline(a []vcomplex.Complex, b []vcomplex.Complex, n int) []vcomplex.Complex {
	mut a_re := []f64{len: n * n}
	mut a_im := []f64{len: n * n}
	mut b_re := []f64{len: n * n}
	mut b_im := []f64{len: n * n}
	for i, value in a {
		a_re[i] = value.re
		a_im[i] = value.im
	}
	for i, value in b {
		b_re[i] = value.re
		b_im[i] = value.im
	}
	mut p1 := []f64{len: n * n}
	mut p2 := []f64{len: n * n}
	mut p3 := []f64{len: n * n}
	mut p4 := []f64{len: n * n}
	blas.dgemm(.no_trans, .no_trans, n, n, n, 1.0, a_re, n, b_re, n, 0.0, mut p1, n)
	blas.dgemm(.no_trans, .no_trans, n, n, n, 1.0, a_im, n, b_im, n, 0.0, mut p2, n)
	blas.dgemm(.no_trans, .no_trans, n, n, n, 1.0, a_re, n, b_im, n, 0.0, mut p3, n)
	blas.dgemm(.no_trans, .no_trans, n, n, n, 1.0, a_im, n, b_re, n, 0.0, mut p4, n)
	mut result := []vcomplex.Complex{len: n * n}
	for i in 0 .. n * n {
		result[i] = vcomplex.Complex{ re: p1[i] - p2[i], im: p3[i] + p4[i] }
	}
	return result
}

fn bench_case(n int, case_name string) ! {
	a_values := make_values(n, case_name)
	b_values := make_values(n, case_name)
	a := vtl.from_array(a_values, [n, n])!
	b := vtl.from_array(b_values, [n, n])!
	for _ in 0 .. warmup_runs {
		_ := four_product_baseline(a_values, b_values, n)
		_ := vtl_la.matmul(a, b)!
	}

	mut baseline_samples := []f64{len: iterations}
	for i in 0 .. iterations {
		started := time.sys_mono_now()
		expected := four_product_baseline(a_values, b_values, n)
		baseline_samples[i] = f64(time.sys_mono_now() - started) / 1_000_000.0
		if i == 0 {
			actual := vtl_la.matmul(a, b)!.to_array()
			for k, value in actual {
				if math.abs(value.re - expected[k].re) > 1e-9 || math.abs(value.im - expected[k].im) > 1e-9 {
					return error('${case_name} n=${n} entry ${k} differs from the baseline')
				}
			}
		}
	}
	mut vtl_samples := []f64{len: iterations}
	for i in 0 .. iterations {
		started := time.sys_mono_now()
		_ := vtl_la.matmul(a, b)!
		vtl_samples[i] = f64(time.sys_mono_now() - started) / 1_000_000.0
	}
	baseline_ms := mean(baseline_samples)
	vtl_ms := mean(vtl_samples)
	println('${case_name} | ${n} | ${baseline_ms:.4f} | ${vtl_ms:.4f} | ${baseline_ms / vtl_ms:.2f}x')
}

fn mean(values []f64) f64 {
	mut total := 0.0
	for value in values {
		total += value
	}
	return total / f64(values.len)
}
