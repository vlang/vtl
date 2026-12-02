module vtl

import math

// geomspace returns `num` samples spaced evenly on a log scale, matching
// NumPy's `numpy.geomspace`. The endpoint is included unless `endpoint` is
// false. Start and stop must be non-zero and have the same sign.
pub fn geomspace[T](start f64, stop f64, num int, endpoint ?bool) !&Tensor[T] {
	if num < 0 {
		return error('geomspace: num must be non-negative')
	}
	if num == 0 {
		return empty[T]([num])
	}
	if start == 0.0 || stop == 0.0 || (start < 0.0) != (stop < 0.0) {
		return error('geomspace: start and stop must be non-zero and have the same sign')
	}
	mut include_end := true
	if v := endpoint {
		include_end = v
	}
	mut result := empty[T]([num])
	result.set([0], cast[T](start))
	if num == 1 {
		return result
	}
	denominator := if include_end { num - 1 } else { num }
	ratio := math.pow(stop / start, 1.0 / f64(denominator))
	for i in 1 .. num {
		result.set([i], cast[T](start * math.pow(ratio, f64(i))))
	}
	if include_end {
		result.set([num - 1], cast[T](stop))
	}
	return result
}
