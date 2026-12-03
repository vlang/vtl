module vtl

// place changes elements of `arr` where `mask` is true to values from
// `values`, cycling through the values in row-major order, matching NumPy's
// `numpy.place`. The mask is applied to the flattened array.
pub fn place[T](mut arr &Tensor[T], mask &Tensor[bool], values &Tensor[T]) ! {
	if mask.size != arr.size {
		return error('place: mask must have the same size as arr')
	}
	mut values_flat := values.flatten()!.to_array()
	mut mask_flat := mask.flatten()!.to_array()
	mut selected := 0
	for flag in mask_flat {
		if flag {
			selected++
		}
	}
	if selected > 0 && values_flat.len == 0 {
		return error('place: values must not be empty when the mask selects elements')
	}
	mut value_index := 0
	for i in 0 .. arr.size {
		if mask_flat[i] {
			arr.set_nth(i, values_flat[value_index % values_flat.len])
			value_index++
		}
	}
}
