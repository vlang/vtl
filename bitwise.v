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

// packbits packs a boolean tensor into a uint8 tensor, eight bits per byte,
// matching NumPy's `numpy.packbits` with `bitorder='big'` for the flattened
// input. The final byte is zero-padded.
pub fn packbits(a &Tensor[bool]) !&Tensor[u8] {
	flat := a.flatten()!.to_array()
	mut bytes := []u8{len: (flat.len + 7) / 8}
	for i, value in flat {
		if value {
			bytes[i / 8] |= u8(1) << u8(7 - (i % 8))
		}
	}
	return from_1d[u8](bytes)
}

// unpackbits expands each uint8 value into 8 boolean values (big bit order),
// matching NumPy's `numpy.unpackbits`.
pub fn unpackbits(a &Tensor[u8]) !&Tensor[bool] {
	flat := a.flatten()!.to_array()
	mut result := []bool{len: flat.len * 8}
	for i, value in flat {
		for bit in 0 .. 8 {
			result[i * 8 + bit] = (value >> u8(7 - bit)) & 1 == 1
		}
	}
	return from_array[bool](result, [result.len])
}