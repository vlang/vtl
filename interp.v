module vtl

// interp performs one-dimensional linear interpolation. For each value in `x`,
// it returns the corresponding interpolated value from `fp` indexed by `xp`,
// matching NumPy's `numpy.interp` for monotonically increasing `xp`. Values
// outside the `xp` range use the first or last `fp` value unless `left` or
// `right` are provided.
pub fn interp(x &Tensor[f64], xp &Tensor[f64], fp &Tensor[f64], left ?f64,
	right ?f64) !&Tensor[f64] {
	if xp.rank() != 1 || fp.rank() != 1 {
		return error('interp: xp and fp must be one-dimensional')
	}
	if xp.size() != fp.size() {
		return error('interp: xp and fp must have the same length')
	}
	if xp.size() == 0 {
		return error('interp: xp and fp must not be empty')
	}
	mut left_value := fp.get_nth(0)
	if v := left {
		left_value = v
	}
	mut right_value := fp.get_nth(fp.size() - 1)
	if v := right {
		right_value = v
	}
	mut result := []f64{len: x.size}
	for i in 0 .. x.size {
		value := x.get_nth(i)
		if value < xp.get_nth(0) {
			result[i] = left_value
			continue
		}
		if value > xp.get_nth(xp.size() - 1) {
			result[i] = right_value
			continue
		}
		// Exact match on the last sample returns that sample's value, matching
		// NumPy, rather than applying the right override or an interval.
		if value == xp.get_nth(xp.size() - 1) {
			result[i] = fp.get_nth(fp.size() - 1)
			continue
		}
		// binary search for the interval
		mut lo := 0
		mut hi := xp.size() - 1
		for hi - lo > 1 {
			mid := (lo + hi) / 2
			if value < xp.get_nth(mid) {
				hi = mid
			} else {
				lo = mid
			}
		}
		x0 := xp.get_nth(lo)
		y0 := fp.get_nth(lo)
		if value == x0 {
			result[i] = y0
			continue
		}
		x1 := xp.get_nth(hi)
		y1 := fp.get_nth(hi)
		// Equal bracketing samples return y0 instead of forming (inf-inf)/(x1-x0).
		if y0 == y1 {
			result[i] = y0
			continue
		}
		if x1 - x0 == 0 {
			result[i] = y0
		} else {
			slope := (y1 - y0) / (x1 - x0)
			result[i] = y0 + (value - x0) * slope
		}
	}
	return from_array[f64](result, x.shape)
}
