module vtl

// lexsort returns the indices that sort `keys` in lexicographic order, using
// the last key as the primary sort key, matching NumPy's `numpy.lexsort`.
pub fn lexsort(keys []&Tensor[int]) !&Tensor[int] {
	if keys.len == 0 {
		return from_1d[int]([]int{})
	}
	n := keys[0].size
	for key in keys {
		if key.size != n {
			return error('lexsort: all keys must have the same length')
		}
	}
	mut order_indices := []int{len: n, init: index}
	for key in keys {
		mut reordered := []int{len: n}
		for i in 0 .. n {
			reordered[i] = key.get_nth(order_indices[i])
		}
		reordered_key := from_1d[int](reordered)!
		order := argsort[int](reordered_key)!
		mut next := []int{len: n}
		for i in 0 .. n {
			next[i] = order_indices[order.get_nth(i)]
		}
		order_indices = next.clone()
	}
	return from_1d[int](order_indices)
}
