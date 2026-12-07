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
	negative := num < 0
	// Casting a negative int to u64 gives its two's-complement low bits.
	bits_value := u64(num)
	if has_width {
		if w == 0 {
			if bits_value == 0 {
				return '0'
			}
			return error('binary_repr: width too small for value')
		}
		if !fits_binary_width(num, negative, bits_value, w) {
			return error('binary_repr: width too small for value')
		}
	} else {
		if negative {
			return error('binary_repr: width is required for negative values')
		}
		if bits_value == 0 {
			return '0'
		}
		w = bit_length(bits_value)
	}
	mut bits := ''
	for i in 0 .. w {
		bit := if i >= 64 { 0 } else { int((bits_value >> u32(i)) & 1) }
		bits = (if bit == 0 { '0' } else { '1' }) + bits
	}
	if bits == '' {
		return '0'
	}
	return bits
}

fn fits_binary_width(num int, negative bool, bits_value u64, w int) bool {
	if w >= 64 {
		return true
	}
	if negative {
		min_value := -(i64(1) << u32(w - 1))
		return i64(num) >= min_value
	}
	return bits_value < (u64(1) << u32(w))
}

fn bit_length(value u64) int {
	mut n := value
	mut len := 0
	for n > 0 {
		n >>= 1
		len++
	}
	return len
}
