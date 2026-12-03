module vtl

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
