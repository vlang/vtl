module vtl

// union1d returns the sorted, unique values present in either input tensor,
// matching NumPy's `numpy.union1d`.
pub fn union1d[T](ar1 &Tensor[T], ar2 &Tensor[T]) !&Tensor[T] {
	a := ar1.flatten()!.to_array()
	b := ar2.flatten()!.to_array()
	mut result := []T{}
	for v in a {
		if !contains_value_union(result, v) {
			result << v
		}
	}
	for v in b {
		if !contains_value_union(result, v) {
			result << v
		}
	}
	result.sort()
	return from_1d[T](result)
}

fn contains_value_union[T](values []T, target T) bool {
	for v in values {
		if v == target {
			return true
		}
	}
	return false
}
