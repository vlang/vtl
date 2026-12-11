module vtl

import math

// DTypeKind groups tensor dtypes by their arithmetic family.
pub enum DTypeKind {
	boolean
	signed_integer
	unsigned_integer
	float
	complex
	string
}

// kind returns the arithmetic family of the dtype.
pub fn (dtype DType) kind() DTypeKind {
	return match dtype {
		.boolean { .boolean }
		.int8, .int16, .int32, .int64, .native_int { .signed_integer }
		.uint8, .uint16, .uint32, .uint64 { .unsigned_integer }
		.float32, .float64 { .float }
		.complex128 { .complex }
		.string { .string }
	}
}

// itemsize returns the element size in bytes.
pub fn (dtype DType) itemsize() int {
	return match dtype {
		.boolean, .int8, .uint8 { 1 }
		.int16, .uint16 { 2 }
		.int32, .uint32, .float32 { 4 }
		.native_int { sizeof(int) }
		.int64, .uint64, .float64 { 8 }
		.complex128 { 16 }
		.string { sizeof(string) }
	}
}

// name returns the V type name used for the dtype.
pub fn (dtype DType) name() string {
	return match dtype {
		.boolean { 'bool' }
		.int8 { 'i8' }
		.int16 { 'i16' }
		.int32 { 'i32' }
		.int64 { 'i64' }
		.native_int { 'int' }
		.uint8 { 'u8' }
		.uint16 { 'u16' }
		.uint32 { 'u32' }
		.uint64 { 'u64' }
		.float32 { 'f32' }
		.float64 { 'f64' }
		.string { 'string' }
		.complex128 { 'complex128' }
	}
}

// is_numeric reports whether the dtype supports arithmetic tensors.
pub fn (dtype DType) is_numeric() bool {
	return dtype.kind() in [.boolean, .signed_integer, .unsigned_integer, .float, .complex]
}

// IntegerInfo describes the exact range of an integer dtype.
pub struct IntegerInfo {
pub:
	bits int
	min  i64
	max  u64
}

// integer_info returns the bit width and exact bounds of an integer dtype.
pub fn integer_info(dtype DType) !IntegerInfo {
	return match dtype {
		.int8 { IntegerInfo{8, i64(-128), 127} }
		.int16 { IntegerInfo{16, -32768, 32767} }
		.int32 { IntegerInfo{32, -2147483648, 2147483647} }
		.int64 { IntegerInfo{64, min_i64, u64(max_i64)} }
		.native_int { IntegerInfo{8 * sizeof(int), i64(min_int), u64(max_int)} }
		.uint8 { IntegerInfo{8, 0, 255} }
		.uint16 { IntegerInfo{16, 0, 65535} }
		.uint32 { IntegerInfo{32, 0, 4294967295} }
		.uint64 { IntegerInfo{64, 0, max_u64} }
		else { return error('dtype ${dtype.name()} is not an integer dtype') }
	}
}

// FloatInfo describes the precision limits of a floating-point dtype.
pub struct FloatInfo {
pub:
	bits  int
	nexp  int
	nmant int
	eps   f64
	max   f64
	min   f64
}

// float_info returns the exponent/mantissa widths and the round-off, largest,
// and smallest positive normal values of a floating-point dtype.
pub fn float_info(dtype DType) !FloatInfo {
	return match dtype {
		.float32 {
			FloatInfo{
				bits:  32
				nexp:  8
				nmant: 23
				eps:   1.1920928955078125e-07
				max:   3.4028234663852886e+38
				min:   1.1754943508222875e-38
			}
		}
		.float64 {
			FloatInfo{
				bits:  64
				nexp:  11
				nmant: 52
				eps:   2.220446049250313e-16
				max:   math.max_f64
				min:   2.2250738585072014e-308
			}
		}
		else { return error('dtype ${dtype.name()} is not a floating-point dtype') }
	}
}
