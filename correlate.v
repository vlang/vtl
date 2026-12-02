module vtl

// correlate computes the one-dimensional cross-correlation of two tensors,
// matching NumPy's `numpy.correlate`. It is equivalent to convolving the first
// input with the reversed second input.
pub fn correlate(a &Tensor[f64], v &Tensor[f64], mode string) !&Tensor[f64] {
	if a.rank() != 1 || v.rank() != 1 {
		return error('correlate: inputs must be one-dimensional')
	}
	la := a.size()
	lv := v.size()
	if la == 0 || lv == 0 {
		return error('correlate: operands must not be empty')
	}
	if mode != 'full' && mode != 'same' && mode != 'valid' {
		return error("correlate: mode must be 'full', 'same', or 'valid'")
	}

	// NumPy's 'valid' window spans every fully overlapping lag, while 'same'
	// is centred on the full correlation with length max(la, lv).
	mut first_lag := 0
	mut out_len := la + lv - 1
	if mode == 'valid' {
		first_lag = if la < lv { la - 1 } else { lv - 1 }
		out_len = if la < lv { lv - la + 1 } else { la - lv + 1 }
	} else if mode == 'same' {
		out_len = if la < lv { lv } else { la }
		first_lag = if la < lv { la / 2 } else { (lv - 1) / 2 }
	}

	a_values := a.flatten()!.to_array()
	v_values := v.flatten()!.to_array()
	mut rv := []f64{len: lv}
	for i, value in v_values {
		rv[lv - 1 - i] = value
	}

	mut result := []f64{len: out_len}
	for j in 0 .. out_len {
		lag := first_lag + j
		k_start := if lag - lv + 1 > 0 { lag - lv + 1 } else { 0 }
		k_end := if lag < la - 1 { lag } else { la - 1 }
		mut acc := 0.0
		for k := k_start; k <= k_end; k++ {
			acc += a_values[k] * rv[lag - k]
		}
		result[j] = acc
	}
	return from_array[f64](result, [out_len])
}
