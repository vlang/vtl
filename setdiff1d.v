module vtl

// setdiff1d returns the sorted, unique values in `ar1` that are not in `ar2`,
// matching NumPy's `numpy.setdiff1d`.
pub fn setdiff1d[T](ar1 &Tensor[T], ar2 &Tensor[T]) !&Tensor[T] {
	a := ar1.flatten()!.to_array()
	b := ar2.flatten()!.to_array()
	mut set := []T{}
	for v in b {
		if !contains_value_setdiff(set, v) {
			set << v
		}
	}
	mut result := []T{}
	for v in a {
		if !contains_value_setdiff(set, v) && !contains_value_setdiff(result, v) {
			result << v
		}
	}
	result.sort()
	return from_1d[T](result)
}

fn contains_value_setdiff[T](values []T, target T) bool {
	for v in values {
		if v == target {
			return true
		}
	}
	return false
}
