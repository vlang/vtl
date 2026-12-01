module vtl

// convolve computes the one-dimensional convolution of two tensors, matching
// NumPy's `numpy.convolve`. The `mode` argument selects `full`, `same`, or
// `valid` output, following NumPy semantics.
pub fn convolve(a &Tensor[f64], v &Tensor[f64], mode string) !&Tensor[f64] {
	if a.rank() != 1 || v.rank() != 1 {
		return error('convolve: inputs must be one-dimensional')
	}
	if mode != 'full' && mode != 'same' && mode != 'valid' {
		return error("convolve: mode must be 'full', 'same', or 'valid'")
	}
	aa, vv := if a.size() < v.size() { v, a } else { a, v }
	la := aa.size()
	lv := vv.size()
	// full convolution length
	full_len := la + lv - 1
	mut full_result := []f64{len: full_len}
	for n in 0 .. full_len {
		mut acc := 0.0
		// k such that 0 <= k < la and 0 <= n-k < lv  => k in [n-lv+1, n]
		mut k_start := n - lv + 1
		if k_start < 0 {
			k_start = 0
		}
		mut k_end := n
		if k_end >= la {
			k_end = la - 1
		}
		for k := k_start; k <= k_end; k++ {
			acc += aa.get_nth(k) * vv.get_nth(n - k)
		}
		full_result[n] = acc
	}
	if mode == 'full' {
		return from_array[f64](full_result, [full_len])
	}
	if mode == 'valid' {
		out_len := la - lv + 1
		if out_len <= 0 {
			return from_array[f64]([]f64{}, [0])
		}
		start := lv - 1
		mut valid := []f64{len: out_len}
		for i in 0 .. out_len {
			valid[i] = full_result[start + i]
		}
		return from_array[f64](valid, [out_len])
	}
	// same: center, length = max(la, lv)
	out_len := if la >= lv { la } else { lv }
	mut same := []f64{len: out_len}
	// offset to center
	offset := (lv - 1) / 2
	for i in 0 .. out_len {
		idx := i + offset
		if idx >= 0 && idx < full_len {
			same[i] = full_result[idx]
		} else {
			same[i] = 0.0
		}
	}
	return from_array[f64](same, [out_len])
}
