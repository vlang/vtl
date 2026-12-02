module vtl

// min_scalar_type returns the smallest VTL integer dtype that can represent
// the given value, matching NumPy's `numpy.min_scalar_type` for integers.
pub fn min_scalar_type(value i64) DType {
	if value == 0 || value == 1 {
		return .uint8
	}
	if value >= 0 {
		if value <= 255 {
			return .uint8
		}
		if value <= 65535 {
			return .uint16
		}
		if value <= 4294967295 {
			return .uint32
		}
		return .uint64
	}
	if value >= -128 {
		return .int8
	}
	if value >= -32768 {
		return .int16
	}
	if value >= -2147483648 {
		return .int32
	}
	return .int64
}
