module vtl

// can_cast reports whether values of dtype `from` can be cast to dtype `to`
// without losing the category of data, matching the conservative dtype-only
// form of NumPy's `numpy.can_cast`. String values only cast to string.
pub fn can_cast(from DType, to DType) bool {
	if from == to {
		return true
	}
	if from == .string || to == .string {
		return false
	}
	// boolean widens to every numeric dtype.
	if from == .boolean {
		return true
	}
	// nothing widens into boolean.
	if to == .boolean {
		return false
	}
	// complex source only casts to complex (identity handled above).
	if from == .complex128 {
		return false
	}
	// float source.
	if from == .float32 || from == .float64 {
		if to == .complex128 {
			return true
		}
		if to == .float64 {
			return true
		}
		if to == .float32 {
			return from == .float32
		}
		// float -> integer is unsafe.
		return false
	}
	// integer source from here.
	if to == .complex128 {
		return true
	}
	if to == .float64 {
		// NumPy's safe-cast rule accepts every integer width into float64.
		return true
	}
	if to == .float32 {
		return int_fits_in_float(from, 24)
	}
	if is_integer_dtype(to) {
		return int_cast_safe(from, to)
	}
	return false
}

fn int_fits_in_float(from DType, mantissa_bits int) bool {
	bits := dtype_bits(from)
	if is_unsigned_integer_dtype(from) {
		return bits <= mantissa_bits
	}
	return bits <= mantissa_bits + 1
}

fn int_cast_safe(from DType, to DType) bool {
	from_signed := is_signed_integer_dtype(from)
	from_unsigned := is_unsigned_integer_dtype(from)
	to_signed := is_signed_integer_dtype(to)
	to_unsigned := is_unsigned_integer_dtype(to)
	from_bits := dtype_bits(from)
	to_bits := dtype_bits(to)
	if from_signed && to_signed {
		return from_bits <= to_bits
	}
	if from_unsigned && to_unsigned {
		return from_bits <= to_bits
	}
	if from_unsigned && to_signed {
		// unsigned source fits in signed dest only if dest has strictly
		// more bits (so its positive range covers the source).
		return from_bits < to_bits
	}
	// signed source -> unsigned dest: signed has negative values.
	return false
}
