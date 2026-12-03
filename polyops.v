module vtl

// polyadd adds two polynomials whose coefficients are given in descending
// order of powers, matching NumPy's `numpy.polyadd`.
pub fn polyadd(a []f64, b []f64) ![]f64 {
	n := if a.len > b.len { a.len } else { b.len }
	mut result := []f64{len: n}
	for i in 0 .. n {
		ai := if i < n - a.len { 0.0 } else { a[i - (n - a.len)] }
		bi := if i < n - b.len { 0.0 } else { b[i - (n - b.len)] }
		result[i] = ai + bi
	}
	return result
}

// polysub subtracts polynomial b from a, with descending coefficients.
pub fn polysub(a []f64, b []f64) ![]f64 {
	n := if a.len > b.len { a.len } else { b.len }
	mut result := []f64{len: n}
	for i in 0 .. n {
		ai := if i < n - a.len { 0.0 } else { a[i - (n - a.len)] }
		bi := if i < n - b.len { 0.0 } else { b[i - (n - b.len)] }
		result[i] = ai - bi
	}
	return result
}

// polymul multiplies two polynomials, with descending coefficients.
pub fn polymul(a []f64, b []f64) ![]f64 {
	if a.len == 0 || b.len == 0 {
		return []f64{}
	}
	// Convert to ascending, convolve, convert back.
	mut asc_a := []f64{len: a.len}
	mut asc_b := []f64{len: b.len}
	for i in 0 .. a.len {
		asc_a[i] = a[a.len - 1 - i]
	}
	for i in 0 .. b.len {
		asc_b[i] = b[b.len - 1 - i]
	}
	mut asc_result := []f64{len: asc_a.len + asc_b.len - 1}
	for i in 0 .. asc_a.len {
		for j in 0 .. asc_b.len {
			asc_result[i + j] += asc_a[i] * asc_b[j]
		}
	}
	mut result := []f64{len: asc_result.len}
	for i in 0 .. asc_result.len {
		result[i] = asc_result[asc_result.len - 1 - i]
	}
	return result
}
