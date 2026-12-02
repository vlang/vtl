module vtl

// polyfromroots returns the coefficients of the polynomial whose roots are the
// given values, matching NumPy's `numpy.poly`. Coefficients are in descending
// order of powers.
pub fn polyfromroots(roots []f64) ![]f64 {
	if roots.len == 0 {
		return [1.0]
	}
	// Start with (x - roots[0]) => ascending [-root, 1].
	mut asc := []f64{len: 2}
	asc[0] = -roots[0]
	asc[1] = 1.0
	for i in 1 .. roots.len {
		// Multiply current polynomial by (x - roots[i]).
		mut factor := []f64{len: 2}
		factor[0] = -roots[i]
		factor[1] = 1.0
		mut next := []f64{len: asc.len + 1}
		for a in 0 .. asc.len {
			for b in 0 .. 2 {
				next[a + b] += asc[a] * factor[b]
			}
		}
		asc = next.clone()
	}
	// Convert ascending to descending.
	mut result := []f64{len: asc.len}
	for i in 0 .. asc.len {
		result[i] = asc[asc.len - 1 - i]
	}
	return result
}
