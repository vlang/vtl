module vtl

import math

// hamming returns the Hamming window of length `m`, matching NumPy's
// `numpy.hamming`.
pub fn hamming(m int) !&Tensor[f64] {
	return symmetric_window(m, fn (i int, n int) f64 {
		return 0.54 - 0.46 * math.cos(2.0 * math.pi * f64(i) / f64(n - 1))
	})
}

// hanning returns the Hanning (Hann) window of length `m`, matching NumPy's
// `numpy.hanning`.
pub fn hanning(m int) !&Tensor[f64] {
	return symmetric_window(m, fn (i int, n int) f64 {
		return 0.5 - 0.5 * math.cos(2.0 * math.pi * f64(i) / f64(n - 1))
	})
}

// bartlett returns the Bartlett (triangular) window of length `m`, matching
// NumPy's `numpy.bartlett`.
pub fn bartlett(m int) !&Tensor[f64] {
	return symmetric_window(m, fn (i int, n int) f64 {
		return 1.0 - math.abs(2.0 * f64(i) / f64(n - 1) - 1.0)
	})
}

// blackman returns the Blackman window of length `m`, matching NumPy's
// `numpy.blackman`.
pub fn blackman(m int) !&Tensor[f64] {
	return symmetric_window(m, fn (i int, n int) f64 {
		return 0.42 - 0.5 * math.cos(2.0 * math.pi * f64(i) / f64(n - 1)) + 0.08 * math.cos(4.0 * math.pi * f64(i) / f64(n - 1))
	})
}

fn symmetric_window(m int, generator fn (int, int) f64) !&Tensor[f64] {
	if m <= 0 {
		return from_array[f64]([]f64{}, [0])
	}
	if m == 1 {
		return from_array[f64]([1.0], [1])
	}
	mut values := []f64{len: m}
	for i in 0 .. m {
		values[i] = generator(i, m)
	}
	return from_array[f64](values, [m])
}
