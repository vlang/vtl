module core

import vtl

fn test_copyto_broadcast() ! {
	mut dst := vtl.zeros[int]([2, 3])
	src := vtl.from_1d([1, 2, 3])!
	vtl.copyto(mut dst, src, none)!
	assert dst.to_array() == [1, 2, 3, 1, 2, 3]
}

fn test_copyto_where() ! {
	mut dst := vtl.zeros[int]([2, 3])
	src := vtl.full[int]([2, 3], 9)
	mask := vtl.from_array([true, false, true, false, true, false], [2, 3])!
	vtl.copyto(mut dst, src, mask)!
	assert dst.to_array() == [9, 0, 9, 0, 9, 0]
}

fn test_copyto_overlap() ! {
	mut dst := vtl.from_2d([[1, 2], [3, 4]])!
	src := dst.transpose([1, 0])!
	vtl.copyto(mut dst, src, none)!
	assert dst.to_array() == [1, 3, 2, 4]
}

fn test_copyto_leading_singleton() ! {
	mut dst := vtl.zeros[int]([3])
	src := vtl.from_2d([[1, 2, 3]])!
	vtl.copyto(mut dst, src, none)!
	assert dst.to_array() == [1, 2, 3]
}

fn test_copyto_overlap_masked() ! {
	mut dst := vtl.from_2d([[1, 2], [3, 4]])!
	src := dst.transpose([1, 0])!
	mask := vtl.from_array([true, true, true, true], [2, 2])!
	vtl.copyto(mut dst, src, mask)!
	assert dst.to_array() == [1, 3, 2, 4]
}
