module vtl

// bitwise_and computes the elementwise bitwise AND with tensor broadcasting.
pub fn (a &Tensor[T]) bitwise_and[T](b &Tensor[T]) !&Tensor[T] {
	return a.nmap[T]([b], fn (values []T, _ []int) T {
		return values[0] & values[1]
	})
}

// bitwise_or computes the elementwise bitwise OR with tensor broadcasting.
pub fn (a &Tensor[T]) bitwise_or[T](b &Tensor[T]) !&Tensor[T] {
	return a.nmap[T]([b], fn (values []T, _ []int) T {
		return values[0] | values[1]
	})
}

// bitwise_xor computes the elementwise bitwise XOR with tensor broadcasting.
pub fn (a &Tensor[T]) bitwise_xor[T](b &Tensor[T]) !&Tensor[T] {
	return a.nmap[T]([b], fn (values []T, _ []int) T {
		return values[0] ^ values[1]
	})
}

// bitwise_invert computes the elementwise one's complement.
pub fn (t &Tensor[T]) bitwise_invert[T]() &Tensor[T] {
	return t.map_values(fn [T](value T) T {
		return ~value
	})
}

// left_shift shifts every integer value left by a scalar number of bits.
pub fn (t &Tensor[T]) left_shift[T](shift int) !&Tensor[T] {
	if shift < 0 || shift >= int(sizeof(T)) * 8 {
		return error('left_shift: shift must be within the integer bit width')
	}
	return t.map_values(fn [shift] [T](value T) T {
		return value << shift
	})
}

// right_shift shifts every integer value right by a scalar number of bits.
pub fn (t &Tensor[T]) right_shift[T](shift int) !&Tensor[T] {
	if shift < 0 || shift >= int(sizeof(T)) * 8 {
		return error('right_shift: shift must be within the integer bit width')
	}
	return t.map_values(fn [shift] [T](value T) T {
		return value >> shift
	})
}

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
		mut bit := 0
		if i < 64 {
			bit = int((bits_value >> u32(i)) & 1)
		} else if negative {
			// Sign-extend the two's complement past the 64-bit int.
			bit = 1
		}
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
