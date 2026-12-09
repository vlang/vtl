module core

import vtl

fn test_result_type_basic() ! {
	assert vtl.result_type([.int32, .float32])! == vtl.DType.float64
	assert vtl.result_type([.int8, .int16])! == vtl.DType.int16
	assert vtl.result_type([.boolean, .float32])! == vtl.DType.float32
}

fn test_result_type_single() ! {
	assert vtl.result_type([.complex128])! == vtl.DType.complex128
}

fn test_result_type_order_independent() ! {
	assert vtl.result_type([.int16, .uint16, .float32])! == vtl.result_type([.float32, .int16,
		.uint16])!
	// NumPy's dtype-only result_type keeps float32 here; only int32+ needs float64.
	assert vtl.result_type([.int16, .uint16, .float32])! == vtl.DType.float32
	assert vtl.result_type([.float32, .int16, .uint16])! == vtl.DType.float32
	assert vtl.result_type([.int32, .float32])! == vtl.DType.float64
	// native_int ties with int64 in the signed fold: canonical ordering must
	// keep the result independent of input order.
	assert vtl.result_type([.int8, .uint32, .native_int])! == vtl.result_type([
		.native_int,
		.int8,
		.uint32,
	])!
	assert vtl.result_type([.uint8, .int16, .native_int])! == vtl.result_type([
		.native_int,
		.uint8,
		.int16,
	])!
}
