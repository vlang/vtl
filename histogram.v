module vtl

import math

// histogram computes a one-dimensional histogram of `a`, matching NumPy's
// `numpy.histogram` for an integer bin count and an optional [low, high]
// range. It returns the bin counts and the bin edges.
pub fn histogram(a &Tensor[f64], bins int, range ?[]f64) !(&Tensor[int], &Tensor[f64]) {
	if bins <= 0 {
		return error('histogram: bins must be positive')
	}
	mut low := math.inf(1)
	mut high := math.inf(-1)
	for i in 0 .. a.size {
		value := a.get_nth(i)
		if math.is_nan(value) {
			continue
		}
		if value < low {
			low = value
		}
		if value > high {
			high = value
		}
	}
	if v := range {
		if v.len != 2 {
			return error('histogram: range must have two values')
		}
		low = v[0]
		high = v[1]
	}
	if high <= low {
		low = 0.0
		high = 1.0
	}
	mut edges_data := []f64{len: bins + 1}
	step := (high - low) / f64(bins)
	for i in 0 .. bins + 1 {
		edges_data[i] = low + f64(i) * step
	}
	edges_data[bins] = high
	mut counts := []int{len: bins}
	for i in 0 .. a.size {
		value := a.get_nth(i)
		if math.is_nan(value) || value < low || value > high {
			continue
		}
		mut index := int((value - low) / step)
		if index >= bins {
			index = bins - 1
		}
		if index < 0 {
			index = 0
		}
		counts[index]++
	}
	edges := from_1d[f64](edges_data)!
	hist := from_1d[int](counts)!
	return hist, edges
}
