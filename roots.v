module vtl

// roots returns the roots of a polynomial whose coefficients are given in
// descending order of powers, matching NumPy's `numpy.roots`.
pub fn roots(coeffs []f64) ![]f64 {
	if coeffs.len == 0 {
		return []f64{}
	}
	// Convert descending to ascending.
	mut ascending := []f64{len: coeffs.len}
	for i in 0 .. coeffs.len {
		ascending[i] = coeffs[coeffs.len - 1 - i]
	}
	poly := polynomial(ascending)!
	return poly.roots()
}
