module core

import vtl

fn test_can_cast_basic() ! {
	assert vtl.can_cast(.int32, .float64)
	assert vtl.can_cast(.float32, .complex128)
	assert !vtl.can_cast(.string, .int32)
	assert vtl.can_cast(.string, .string)
	assert !vtl.can_cast(.complex128, .float32)
	assert !vtl.can_cast(.float64, .int8)
	assert !vtl.can_cast(.int64, .uint8)
}

fn test_can_cast_integer_to_float() ! {
	// NumPy 2.x safe casting: every integer dtype widens to float64, while
	// float32 only holds integers with at most 24 significant bits.
	assert vtl.can_cast(.int64, .float64)
	assert vtl.can_cast(.uint64, .float64)
	assert vtl.can_cast(.uint16, .float32)
	assert !vtl.can_cast(.int32, .float32)
}
