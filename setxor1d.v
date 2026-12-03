module vtl

// setxor1d returns the sorted, unique values that are in exactly one of the
// two inputs, matching NumPy's `numpy.setxor1d`.
pub fn setxor1d[T](ar1 &Tensor[T], ar2 &Tensor[T]) !&Tensor[T] {
	a := ar1.flatten()!.to_array()
	b := ar2.flatten()!.to_array()
	mut setb := []T{}
	for v in b {
		if !contains_value_xor(setb, v) {
			setb << v
		}
	}
	mut result := []T{}
	for v in a {
		if !contains_value_xor(setb, v) && !contains_value_xor(result, v) {
			result << v
		}
	}
	for v in b {
		// in b but not in a
		mut ina := false
		for x in a {
			if x == v {
				ina = true
				break
			}
		}
		if !ina && !contains_value_xor(result, v) {
			result << v
		}
	}
	result.sort()
	return from_1d[T](result)
}

fn contains_value_xor[T](values []T, target T) bool {
	for v in values {
		if v == target {
			return true
		}
	}
	return false
}
