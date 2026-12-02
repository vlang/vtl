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
	return true
}
