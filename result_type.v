module vtl

// result_type returns the common dtype for a list of dtypes, matching the
// dtype-only form of NumPy's `numpy.result_type`. A single dtype is returned
// unchanged; an empty list is an error.
pub fn result_type(dtypes []DType) !DType {
	if dtypes.len == 0 {
		return error('result_type: at least one dtype is required')
	}
	mut result := dtypes[0]
	for dtype in dtypes[1..] {
		result = promote_types(result, dtype)!
	}
	return result
}
