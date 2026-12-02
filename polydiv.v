module vtl

// polydiv divides polynomial a by polynomial b, returning quotient and
// remainder, matching NumPy's `numpy.polydiv`. Coefficients are in
// descending order of powers.
pub fn polydiv(a []f64, b []f64) !([]f64, []f64) {
	if b.len == 0 {
		return error('polydiv: divisor must not be empty')
	}
	// Trim leading zeros.
	mut aa := a.clone()
	mut bb := b.clone()
	for aa.len > 1 && aa[0] == 0.0 {
		aa.delete(0)
	}
	for bb.len > 1 && bb[0] == 0.0 {
		bb.delete(0)
	}
	if bb.len == 1 && bb[0] == 0.0 {
		return error('polydiv: divisor must not be zero')
	}
	if aa.len < bb.len {
		return []f64{len: 1, init: 0.0}, aa
	}
	mut quotient := []f64{len: aa.len - bb.len + 1}
	mut remainder := aa.clone()
	for i in 0 .. quotient.len {
		coef := remainder[i] / bb[0]
		quotient[i] = coef
		for j in 0 .. bb.len {
			remainder[i + j] -= coef * bb[j]
		}
	}
	// Remainder tail (degree < divisor degree).
	mut rem := remainder[quotient.len..].clone()
	if rem.len == 0 {
		rem = []f64{len: 1, init: 0.0}
	}
	// Trim quotient leading zeros? Keep standard.
	return quotient, rem
}
