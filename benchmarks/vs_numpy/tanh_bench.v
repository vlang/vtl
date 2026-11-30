// End-to-end VTL contiguous tanh benchmark. Compile with -prod, then run the binary.
module main

import time
import vtl
import vtl.stats
import vtl.benchmarks.util as bu

fn main() {
	bu.print_header('VTL contiguous tanh benchmark (f64)')
	println('Benchmark | Size | Avg (ms) | checksum')
	println('----------+------+----------+---------')
	for n in [100_000, 1_000_000] {
		mut values := []f64{len: n}
		for i in 0 .. n {
			values[i] = f64(i % 1000 + 1) / 1000.0
		}
		tensor := vtl.from_array(values, [n])!
		for _ in 0 .. 3 {
			_ = vtl.tanh_promoted[f64, f64](tensor) or { panic(err) }
		}
		mut samples := []f64{len: 10}
		mut checksum := 0.0
		for i in 0 .. samples.len {
			started := time.sys_mono_now()
			result := vtl.tanh_promoted[f64, f64](tensor) or { panic(err) }
			samples[i] = f64(time.sys_mono_now() - started) / 1_000_000.0
			checksum = stats.sum(result)
		}
		mean := bu.mean_time_ms(mut samples)
		println('vtl_tanh | ${n} | ${mean:.4f} | checksum=${checksum:.6f}')
	}
	println('\nNumPy reference: numpy_tanh_baseline.py')
}
