module vtl

// issubdtype reports whether `a` is a subtype of `b`, matching the dtype
// category form of NumPy's `numpy.issubdtype`. Exact matches and shared
// numeric categories (integer, floating, complex, boolean, string) are
// considered subtypes.
pub fn issubdtype(a DType, b DType) bool {
	if a == b {
		return true
	}
	return dtype_category(a) == dtype_category(b)
}

fn dtype_category(dtype DType) string {
	match dtype {
		.int8, .int16, .int32, .int64, .native_int, .uint8, .uint16, .uint32, .uint64 {
			return 'integer'
		}
		.float32, .float64 {
			return 'floating'
		}
		.complex128 {
			return 'complex'
		}
		.boolean {
			return 'boolean'
		}
		.string {
			return 'string'
		}
	}
}
