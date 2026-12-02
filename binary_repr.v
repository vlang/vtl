module vtl

// binary_repr returns the binary representation of an integer as a string,
// matching NumPy's `numpy.binary_repr`. For negative values, `width` is
// required and two's complement is used.
pub fn binary_repr(num int, width ?int) !string {
	mut w := 0
	if v := width {
		w = v
	}
	if num < 0 {
		if w == 0 {
			return error('binary_repr: width is required for negative values')
		}
		return binary_repr(num + (1 << w), w)
	}
	mut x := num
	mut bits := ''
	if w == 0 {
		if x == 0 {
			return '0'
		}
		for x > 0 {
			bit := x % 2
			bits = (if bit == 0 { '0' } else { '1' }) + bits
			x /= 2
		}
		return bits
	}
	for _ in 0 .. w {
		bit := x % 2
		bits = (if bit == 0 { '0' } else { '1' }) + bits
		x /= 2
	}
	return bits
}
