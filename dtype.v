module vtl

import math.complex as vcomplex

// DType describes the element types currently supported by VTL tensors.
pub enum DType {
	boolean
	int8
	int16
	int32
	int64
	native_int
	uint8
	uint16
	uint32
	uint64
	float32
	float64
	string
	complex128
}

// dtype_of returns the VTL dtype corresponding to the compile-time type T.
pub fn dtype_of[T]() DType {
	$if T is bool {
		return .boolean
	} $else $if T is i8 {
		return .int8
	} $else $if T is i16 {
		return .int16
	} $else $if T is i32 {
		return .int32
	} $else $if T is i64 {
		return .int64
	} $else $if T is int {
		return .native_int
	} $else $if T is u8 {
		return .uint8
	} $else $if T is u16 {
		return .uint16
	} $else $if T is u32 {
		return .uint32
	} $else $if T is u64 {
		return .uint64
	} $else $if T is f32 {
		return .float32
	} $else $if T is f64 {
		return .float64
	} $else $if T is vcomplex.Complex {
		return .complex128
	} $else $if T is string {
		return .string
	} $else {
		panic('${T.name} is not a supported VTL tensor dtype')
	}
}

// dtype returns the element dtype of the receiver tensor.
pub fn (t &Tensor[T]) dtype[T]() DType {
	return dtype_of[T]()
}

// promote_types returns the common dtype for two array dtypes. Its numeric
// rules are modeled on NumPy, using the integer and floating-point types VTL
// currently supports. If VTL has no signed integer width that can represent
// both inputs, it promotes to float64. Mixing strings with other dtypes is
// rejected; scalar-value weak promotion is not part of this dtype-only API.
pub fn promote_types(a DType, b DType) !DType {
	if a == b {
		return a
	}
	if a == .string || b == .string {
		return error('cannot promote string dtype with a different dtype')
	}
	if a == .boolean {
		return b
	}
	if b == .boolean {
		return a
	}
	if a == .complex128 || b == .complex128 {
		return .complex128
	}
	if a == .float64 || b == .float64 {
		return .float64
	}
	if a == .float32 || b == .float32 {
		integer_dtype := if a == .float32 { b } else { a }
		if integer_dtype == .float32 || dtype_bits(integer_dtype) <= 24 {
			return .float32
		}
		return .float64
	}
	a_signed := is_signed_integer_dtype(a)
	b_signed := is_signed_integer_dtype(b)
	a_unsigned := is_unsigned_integer_dtype(a)
	b_unsigned := is_unsigned_integer_dtype(b)
	if a_signed && b_signed {
		return widest_signed_dtype(a, b)
	}
	if a_unsigned && b_unsigned {
		return widest_unsigned_dtype(a, b)
	}
	if (a_signed && b_unsigned) || (a_unsigned && b_signed) {
		signed := if a_signed { a } else { b }
		unsigned := if a_unsigned { a } else { b }
		signed_bits := dtype_bits(signed)
		unsigned_bits := dtype_bits(unsigned)
		if signed_bits > unsigned_bits {
			return signed
		}
		minimum_signed_bits := if signed_bits > unsigned_bits + 1 {
			signed_bits
		} else {
			unsigned_bits + 1
		}
		if wider_signed := smallest_signed_dtype(minimum_signed_bits) {
			return wider_signed
		}
		return .float64
	}
	return error('unsupported dtype promotion: ${a} and ${b}')
}

fn is_signed_integer_dtype(dtype DType) bool {
	return dtype == .int8 || dtype == .int16 || dtype == .int32 || dtype == .int64
		|| dtype == .native_int
}

fn is_unsigned_integer_dtype(dtype DType) bool {
	return dtype == .uint8 || dtype == .uint16 || dtype == .uint32 || dtype == .uint64
}

fn dtype_bits(dtype DType) int {
	return match dtype {
		.int8, .uint8 { 8 }
		.int16, .uint16 { 16 }
		.int32 { 32 }
		.uint32 { 32 }
		.int64, .uint64 { 64 }
		.native_int { int(sizeof(int) * 8) }
		else { 0 }
	}
}

fn widest_signed_dtype(a DType, b DType) DType {
	a_bits := dtype_bits(a)
	b_bits := dtype_bits(b)
	if a_bits > b_bits {
		return a
	}
	if b_bits > a_bits {
		return b
	}
	if a == .native_int {
		return b
	}
	if b == .native_int {
		return a
	}
	return a
}

fn widest_unsigned_dtype(a DType, b DType) DType {
	if dtype_bits(a) >= dtype_bits(b) {
		return a
	}
	return b
}

fn smallest_signed_dtype(minimum_bits int) ?DType {
	// Prefer fixed-width int64 over native_int when both represent the range.
	candidates := [DType.int8, DType.int16, DType.int32, DType.int64, DType.native_int]
	mut best_bits := 65
	mut best := DType.native_int
	for candidate in candidates {
		bits := dtype_bits(candidate)
		if bits >= minimum_bits && bits < best_bits {
			best_bits = bits
			best = candidate
		}
	}
	if best_bits == 65 {
		return none
	}
	return best
}

// result_type returns the common dtype for a list of dtypes, matching the
// dtype-only form of NumPy's `numpy.result_type`. A single dtype is returned
// unchanged; an empty list is an error. The result depends only on the set of
// input dtypes, not on their order.
pub fn result_type(dtypes []DType) !DType {
	if dtypes.len == 0 {
		return error('result_type: at least one dtype is required')
	}
	if dtypes.len == 1 {
		return dtypes[0]
	}
	mut has_string := false
	for d in dtypes {
		if d == .string {
			has_string = true
		}
	}
	if has_string {
		for d in dtypes {
			if d != .string {
				return error('result_type: cannot mix string with other dtypes')
			}
		}
		return .string
	}
	for d in dtypes {
		if d == .complex128 {
			return .complex128
		}
	}
	mut all_bool := true
	mut ints := []DType{}
	mut floats := []DType{}
	for d in dtypes {
		if d == .boolean {
			// boolean is the identity element in promotion.
		} else if d == .float32 || d == .float64 {
			floats << d
			all_bool = false
		} else {
			ints << d
			all_bool = false
		}
	}
	if all_bool {
		return .boolean
	}
	mut result := DType.boolean
	mut has_int := ints.len > 0
	mut has_float := floats.len > 0
	if has_int {
		// promote_types is symmetric but not associative: int8 + uint32 gives
		// int64, which then absorbs native_int, while native_int + int8 stays
		// native_int. Fold in a canonical order so the result depends only on
		// the set of input dtypes.
		ints.sort_with_compare(fn (a &DType, b &DType) int {
			a_bits := dtype_bits(*a)
			b_bits := dtype_bits(*b)
			if a_bits != b_bits {
				return a_bits - b_bits
			}
			if *a == .native_int && *b != .native_int {
				return 1
			}
			if *b == .native_int && *a != .native_int {
				return -1
			}
			return int(*a) - int(*b)
		})
		mut r := ints[0]
		for d in ints[1..] {
			r = promote_types(r, d)!
		}
		result = r
	}
	if has_float {
		mut r := floats[0]
		for d in floats[1..] {
			r = promote_types(r, d)!
		}
		// Promote each original integer against the float result: folding the
		// integers first loses their individual widths and can widen float32
		// to float64 (e.g. int16 + uint16 folds to int32).
		for d in ints {
			r = promote_types(r, d)!
		}
		result = r
	}
	if !has_int && !has_float {
		return .boolean
	}
	return result
}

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
