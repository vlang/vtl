module vtl

// isdtype reports whether `dtype` belongs to the given kind, matching NumPy
// 2.0's `numpy.isdtype`. Supported kinds are 'bool', 'int', 'uint', 'real',
// 'inexact', 'complex', and 'numeric'.
pub fn isdtype(dtype DType, kind string) bool {
	match kind {
		'bool' {
			return dtype == .boolean
		}
		'int' {
			return dtype == .int8 || dtype == .int16 || dtype == .int32 || dtype == .int64 || dtype == .native_int
		}
		'uint' {
			return dtype == .uint8 || dtype == .uint16 || dtype == .uint32 || dtype == .uint64
		}
		'real' {
			return dtype == .int8 || dtype == .int16 || dtype == .int32 || dtype == .int64
				|| dtype == .native_int || dtype == .uint8 || dtype == .uint16 || dtype == .uint32
				|| dtype == .uint64 || dtype == .float32 || dtype == .float64
		}
		'inexact' {
			return dtype == .float32 || dtype == .float64 || dtype == .complex128
		}
		'complex' {
			return dtype == .complex128
		}
		'numeric' {
			return dtype != .string
		}
		else {
			return false
		}
	}
}
