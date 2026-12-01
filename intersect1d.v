module vtl

// intersect1d returns the sorted, unique values that are present in both
// input tensors, matching NumPy's `numpy.intersect1d` (assume_unique=false).
pub fn intersect1d[T](ar1 &Tensor[T], ar2 &Tensor[T]) !&Tensor[T] {
	a := ar1.flatten()!.to_array()
	b := ar2.flatten()!.to_array()
	mut set := []T{}
	for v in b {
		if !contains_value(set, v) {
			set << v
		}
	}
	mut result := []T{}
	for v in a {
		if contains_value(set, v) && !contains_value(result, v) {
			result << v
		}
	}
	result.sort()
	return from_1d[T](result)
}

fn contains_value[T](values []T, target T) bool {
	for v in values {
		if v == target {
			return true
		}
	}
	return false
}
