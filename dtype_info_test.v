module vtl

import math

fn test_dtype_kind_and_itemsize() {
	assert dtype_of[bool]().kind() == .boolean
	assert dtype_of[f64]().kind() == .float
	assert dtype_of[i32]().kind() == .signed_integer
	assert dtype_of[u32]().kind() == .unsigned_integer
	assert dtype_of[string]().kind() == .string
	assert dtype_of[f64]().itemsize() == 8
	assert dtype_of[f32]().itemsize() == 4
	assert dtype_of[i8]().itemsize() == 1
	assert dtype_of[u16]().itemsize() == 2
	assert dtype_of[int]().itemsize() == sizeof(int)
}

fn test_dtype_names_and_numeric_flags() {
	assert DType.float64.name() == 'f64'
	assert DType.string.name() == 'string'
	assert DType.complex128.name() == 'complex128'
	assert DType.float32.is_numeric()
	assert DType.uint8.is_numeric()
	assert !DType.string.is_numeric()
}

fn test_integer_info_bounds() {
	signed := integer_info(DType.int8)!
	assert signed.bits == 8
	assert signed.min == -128
	assert signed.max == 127
	unsigned := integer_info(DType.uint8)!
	assert unsigned.min == 0
	assert unsigned.max == 255
	wide := integer_info(DType.int64)!
	assert wide.min == min_i64
	assert wide.max == u64(max_i64)
}

fn test_integer_info_rejects_float_dtype() {
	integer_info(DType.float64) or {
		assert err.msg().contains('not an integer')
		return
	}
	assert false, 'float dtype should not have integer info'
}

fn test_float_info_precision() {
	info := float_info(DType.float64)!
	assert info.bits == 64
	assert info.nexp == 11
	assert info.nmant == 52
	assert info.eps == 2.220446049250313e-16
	assert info.max == math.max_f64
	single := float_info(DType.float32)!
	assert single.bits == 32
	assert single.nexp == 8
	assert single.nmant == 23
	assert math.abs(single.eps - 1.1920928955078125e-07) < 1e-20
}

fn test_float_info_rejects_integer_dtype() {
	float_info(DType.int32) or {
		assert err.msg().contains('not a floating-point')
		return
	}
	assert false, 'integer dtype should not have float info'
}
