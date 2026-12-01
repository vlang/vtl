// Dense f64 whole-tensor reductions (min, max, argmin, argmax, ptp, sum, mean).
// Compile with -prod from ~/.vmodules, then run the binary.
module main

import os
import time
import vtl
import vtl.stats

const iterations = 15

fn bench(name string, size int, f fn () f64) {
	_ = f()
	_ = f()
	mut samples := []f64{len: iterations}
	mut result := 0.0
	for i in 0 .. iterations {
		started := time.sys_mono_now()
		result = f()
		samples[i] = f64(time.sys_mono_now() - started) / 1_000_000.0
	}
	samples.sort()
	println('vtl ${name} ${size} f64 | ${samples[iterations / 2]:.4} ms')
	println('checksum ${name}: ${result:.1}')
}

fn main() {
	requested := os.getenv('VTL_REDUCTIONS_BENCH_SIZE')
	size := if requested == '' { 1_048_576 } else { requested.int() }
	mut values := []f64{len: size}
	for i in 0 .. size {
		values[i] = f64((i * 7919) % 2001) - 1000.0
	}
	t := vtl.from_1d[f64](values)!
	bench('min', size, fn [t] () f64 {
		return stats.min[f64](t)
	})
	bench('max', size, fn [t] () f64 {
		return stats.max[f64](t)
	})
	bench('argmin', size, fn [t] () f64 {
		return f64(t.argmin_flat() or { -1 })
	})
	bench('argmax', size, fn [t] () f64 {
		return f64(t.argmax_flat() or { -1 })
	})
	bench('ptp', size, fn [t] () f64 {
		return stats.ptp[f64](t) or { -1 }
	})
	bench('sum', size, fn [t] () f64 {
		return stats.sum[f64](t)
	})
	bench('mean', size, fn [t] () f64 {
		return stats.mean[f64](t)
	})
}
