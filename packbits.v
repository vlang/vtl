module vtl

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
