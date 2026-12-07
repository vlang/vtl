module vtl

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
