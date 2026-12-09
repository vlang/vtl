module vtl

import math

// isin returns a boolean tensor indicating whether each element occurs in
// test_elements. It preserves the shape and logical iteration order of the
// input, including for non-contiguous views.
pub fn isin[T](elements &Tensor[T], test_elements &Tensor[T]) &Tensor[bool] {
	mut sorted := test_elements.to_array()
	sorted.sort_with_compare(fn [T](a &T, b &T) int {
		return compare_isin_values[T](*a, *b)
	})
	mut result := empty[bool](elements.shape, memory: .row_major)
	mut iter := elements.iterator[T]()
	mut linear := 0
	for {
		value, _ := iter.next() or { break }
		result.set_nth(linear, sorted_contains[T](sorted, value))
		linear++
	}
	return result
}

fn sorted_contains[T](sorted []T, value T) bool {
	$if T is f32 || T is f64 {
		if math.is_nan(f64(value)) {
			return false
		}
	}
	mut low := 0
	mut high := sorted.len
	for low < high {
		middle := low + (high - low) / 2
		if compare_isin_values[T](sorted[middle], value) < 0 {
			low = middle + 1
		} else {
			high = middle
		}
	}
	return low < sorted.len && sorted[low] == value
}

fn compare_isin_values[T](a T, b T) int {
	$if T is bool {
		if a == b {
			return 0
		}
		return if a { 1 } else { -1 }
	} $else {
		return compare_sort_values[T](a, b)
	}
}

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
