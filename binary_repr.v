module vtl

// binary_repr returns the binary representation of an integer as a string,
// matching NumPy's `numpy.binary_repr`. For negative values, `width` is
// required and two's complement is used.
pub fn binary_repr(num int, width ?int) !string {
	has_width := width != none
	mut w := 0
	if v := width {
		w = v
	}
	if w < 0 {
		return error('binary_repr: width must be non-negative')
	}
	mut n := num
	if num < 0 {
		if !has_width || w == 0 {
			return error('binary_repr: width is required for negative values')
		}
		if num < -(1 << (w - 1)) {
			return error('binary_repr: width too small for value')
		}
		n = (1 << w) + num
	}
	if has_width {
		if w == 0 {
			if n == 0 {
				return '0'
			}
			return error('binary_repr: width too small for value')
		}
		if n >= (1 << w) {
			return error('binary_repr: width too small for value')
		}
	} else {
		if n == 0 {
			return '0'
		}
		mut tmp := n
		w = 0
		for tmp > 0 {
			w++
			tmp /= 2
		}
	}
	mut x := n
	mut bits := ''
	for _ in 0 .. w {
		bit := x % 2
		bits = (if bit == 0 { '0' } else { '1' }) + bits
		x /= 2
	}
	if bits == '' {
		return '0'
	}
	return bits
}
