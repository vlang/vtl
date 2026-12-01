module vtl

// correlate computes the one-dimensional cross-correlation of two tensors,
// matching NumPy's `numpy.correlate`. It is equivalent to convolving the first
// input with the reversed second input.
pub fn correlate(a &Tensor[f64], v &Tensor[f64], mode string) !&Tensor[f64] {
	la := a.size()
	lv := v.size()
	values := v.flatten()!.to_array()
	mut rv := []f64{len: lv}
	for i, value in values {
		rv[lv - 1 - i] = value
	}
	full_len := la + lv - 1
	mut full_result := []f64{len: full_len}
	for n in 0 .. full_len {
		mut acc := 0.0
		mut k_start := n - lv + 1
		if k_start < 0 {
			k_start = 0
		}
		mut k_end := n
		if k_end >= la {
			k_end = la - 1
		}
		for k := k_start; k <= k_end; k++ {
			acc += a.get_nth(k) * rv[n - k]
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
	if mode == 'same' {
		out_len := la
		offset := (lv - 1) / 2
		mut same := []f64{len: out_len}
		for i in 0 .. out_len {
			idx := i + offset
			if idx < full_len {
				same[i] = full_result[idx]
			}
		}
		return from_array[f64](same, [out_len])
	}
	return error("correlate: mode must be 'full', 'same', or 'valid'")
}
