module vtl

import math

// unwrap removes discontinuities from a phase tensor by adding multiples of
// `period` (default 2*pi) so that consecutive differences stay within
// `discont` (default pi), matching NumPy's `numpy.unwrap`. The unwrap is
// performed along `axis` (default -1).
pub fn unwrap(p &Tensor[f64], discont ?f64, period ?f64, axis ?int) !&Tensor[f64] {
	mut d := math.pi
	if v := discont {
		d = v
	}
	mut per := 2.0 * math.pi
	if v := period {
		per = v
	}
	mut ax := -1
	if v := axis {
		ax = v
	}
	rank := p.rank()
	if rank == 0 {
		return from_array[f64](p.to_array(), p.shape)
	}
	ax = if ax < 0 { ax + rank } else { ax }
	if ax < 0 || ax >= rank {
		return error('unwrap: axis out of bounds')
	}
	// Move axis to last if needed.
	mut perm := []int{}
	mut need_permute := ax != rank - 1
	if need_permute {
		for i in 0 .. rank {
			if i != ax {
				perm << i
			}
		}
		perm << ax
	}
	work := if need_permute { p.transpose(perm)! } else { p }
	result := unwrap_last_axis(work, d, per)!
	if need_permute {
		// inverse permutation
		mut inv := []int{len: rank}
		for i in 0 .. rank {
			inv[perm[i]] = i
		}
		return result.transpose(inv)!
	}
	return result
}

fn unwrap_last_axis(p &Tensor[f64], discont f64, period f64) !&Tensor[f64] {
	shape := p.shape.clone()
	rank := shape.len
	axis_len := shape[rank - 1]
	if axis_len <= 1 {
		return from_array[f64](p.to_array(), shape)
	}
	mut prefix := 1
	for i in 0 .. rank - 1 {
		prefix *= shape[i]
	}
	if prefix == 0 {
		prefix = 1
	}
	orig := p.to_array()
	mut data := orig.clone()
	for line in 0 .. prefix {
		base := line * axis_len
		mut dd := []f64{len: axis_len - 1}
		for i in 0 .. axis_len - 1 {
			dd[i] = orig[base + i + 1] - orig[base + i]
		}
		mut ph := []f64{len: axis_len - 1}
		for i in 0 .. axis_len - 1 {
			d := dd[i]
			mut ddmod := math.mod(d + discont, period) - discont
			if ddmod == -discont && d > 0 {
				ddmod = discont
			}
			ph[i] = ddmod - d
			if math.abs(d) < discont {
				ph[i] = 0
			}
		}
		mut cum := 0.0
		for i in 0 .. axis_len - 1 {
			cum += ph[i]
			data[base + i + 1] = orig[base + i + 1] + cum
		}
	}
	return from_array[f64](data, shape)
}
