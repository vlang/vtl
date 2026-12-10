module storage

fn test_cpu_with_default() {
	s := storage[f64](2, 0, 1.0)
	array := s.to_array()
	assert array.len == 2
	assert array[0] == 1.0
	assert array[1] == 1.0
}

fn test_cpu_offset_shares_backing_storage() {
	mut base := from_array[f64]([1.0, 2.0, 3.0, 4.0])
	mut view := base.offset[f64](1)
	assert view.data.len == 3
	assert view.get[f64](0) == 2.0
	view.set[f64](1, 30.0)
	assert base.get[f64](2) == 30.0
	base.set[f64](3, 40.0)
	assert view.get[f64](2) == 40.0
}
