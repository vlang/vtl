module main

import vtl
import vtl.storage as buffer

fn test_contiguous_view_metadata_and_values() ! {
	backing := [f64(1), 2, 3, 4]
	view := buffer.contiguous(backing, [2, 2])!
	assert view.strides() == [2, 1]
	assert view.offset() == 0
	assert view.is_mutable()
	assert view.values() == [f64(1), 2, 3, 4]
	assert view.is_zero_copy_eligible()

	meta := view.metadata()
	assert meta.shape == [2, 2]
	assert meta.strides == [2, 1]
	assert meta.element_size == 8
	assert meta.mutable
}

fn test_borrow_supports_strided_and_offset_views() ! {
	backing := [f64(1), 2, 3, 4, 5, 6, 7, 8]
	view := buffer.borrow(backing, [2, 2], [4, 1], 0, false)!
	assert view.values() == [f64(1), 2, 5, 6]
	assert !view.is_mutable()
	assert !view.is_zero_copy_eligible()

	offset_view := buffer.borrow(backing, [2], [2], 1, true)!
	assert offset_view.values() == [f64(2), 4]
	assert !offset_view.is_zero_copy_eligible()
}

fn test_borrow_rejects_bad_layouts() ! {
	buffer.borrow([f64(1), 2, 3], [2], [1], 3, true) or {
		assert err.msg().contains('outside the buffer')
		return
	}
	assert false, 'out-of-bounds view should be rejected'
}

fn test_borrow_rejects_overlapping_strides() ! {
	buffer.borrow([f64(1), 2, 3, 4], [2, 2], [1, 1], 0, true) or {
		assert err.msg().contains('overlapping stride')
		return
	}
	assert false, 'overlapping strides should be rejected'
}

fn test_borrow_rejects_rank_mismatch() ! {
	buffer.borrow([f64(1)], [1], [1, 1], 0, true) or {
		assert err.msg().contains('same rank')
		return
	}
	assert false, 'rank mismatch should be rejected'
}

fn test_borrow_rejects_non_positive_stride() ! {
	buffer.borrow([f64(1)], [1], [0], 0, true) or {
		assert err.msg().contains('positive')
		return
	}
	assert false, 'non-positive stride should be rejected'
}

fn test_borrow_rejects_negative_offset() ! {
	buffer.borrow([f64(1)], [1], [1], -1, true) or {
		assert err.msg().contains('non-negative')
		return
	}
	assert false, 'negative offset should be rejected'
}

fn test_copy_fallback_is_independent() ! {
	mut backing := [f64(1), 2, 3, 4]
	view := buffer.contiguous(backing, [2, 2])!
	tensor := view.to_tensor()!
	backing[0] = 99
	assert tensor.get_nth[f64](0) == 1
	assert tensor.to_array() == [f64(1), 2, 3, 4]
}

fn test_zero_copy_wrap_shares_buffer() ! {
	mut backing := [f64(1), 2, 3, 4]
	view := buffer.contiguous(backing, [2, 2])!
	tensor := view.as_borrowed_tensor()!
	backing[0] = 99
	assert tensor.get_nth[f64](0) == 99
	assert tensor.strides == [2, 1]
}

fn test_non_eligible_view_rejects_zero_copy() ! {
	backing := [f64(1), 2, 3, 4, 5, 6]
	view := buffer.borrow(backing, [2, 2], [3, 1], 0, true)!
	view.as_borrowed_tensor() or {
		assert err.msg().contains('use to_tensor instead')
		return
	}
	assert false, 'strided view should require a copy'
}

fn test_empty_shape_has_zero_elements() ! {
	view := buffer.contiguous([]f64{}, [0, 3])!
	assert buffer.element_count([0, 3])! == 0
	assert view.values().len == 0
	assert view.is_zero_copy_eligible()
}

fn test_element_count_rejects_unrepresentable_shapes() {
	big := [9223372036854775807, 2]
	buffer.element_count(big) or {
		assert err.msg().contains('overflow')
		return
	}
	assert false, 'overflowing element count should be rejected'
}

fn test_contiguous_rejects_unrepresentable_shapes() {
	buffer.contiguous([]f64{}, [9223372036854775807, 2]) or {
		assert err.msg().contains('overflow')
		return
	}
	assert false, 'overflowing contiguous shape should be rejected'
}

fn test_contiguous_preserves_positive_strides_for_empty_shapes() ! {
	backing := []f64{}
	view := buffer.contiguous(backing, [2, 0, 3])!
	assert view.strides() == [3, 3, 1]
	assert view.values().len == 0
	assert view.is_zero_copy_eligible()
	assert view.to_tensor()!.shape == [2, 0, 3]
}

fn test_read_only_view_rejects_zero_copy() ! {
	backing := [f64(1), 2, 3, 4]
	view := buffer.borrow(backing, [2, 2], [2, 1], 0, false)!
	assert view.values() == [f64(1), 2, 3, 4]
	view.as_borrowed_tensor() or {
		assert err.msg().contains('read-only')
		return
	}
	assert false, 'read-only view should require a copy'
}

fn test_empty_shape_with_huge_dimensions_is_usable() ! {
	view := buffer.contiguous([]f64{}, [max_int, 2, 0])!
	assert view.values().len == 0
	assert view.is_zero_copy_eligible()
	assert view.metadata().shape == [max_int, 2, 0]
	assert buffer.element_count([max_int])! == max_int
}

fn test_root_from_borrowed_validates_and_shares_buffer() ! {
	mut backing := [f64(1), 2, 3, 4]
	tensor := vtl.from_borrowed(backing, [2, 2], [2, 1], 0, true)!
	assert tensor.shape == [2, 2]
	backing[0] = 99
	assert tensor.get_nth[f64](0) == 99

	vtl.from_borrowed(backing, [2, 2], [1, 1], 0, true) or {
		assert err.msg().contains('overlapping stride')
		return
	}
	assert false, 'root entry point must validate the layout'
}

fn root_view_shape(view vtl.BufferView[f64]) []int {
	return view.shape()
}

fn test_metadata_round_trips_through_storage() ! {
	backing := [f64(1), 2, 3, 4, 5, 6]
	tensor := vtl.from_borrowed(backing, [2, 3], [3, 1], 0, true)!
	metadata := tensor.buffer_metadata(true)
	assert metadata.shape == [2, 3]
	assert metadata.strides == [3, 1]
	assert metadata.offset == 0
	assert metadata.element_size == 8
	assert metadata.mutable

	other := [f64(10), 20, 30, 40, 50, 60]
	restored := vtl.from_buffer_metadata(other, metadata)!
	assert restored.shape == [2, 3]
	assert restored.strides == [3, 1]
	assert restored.to_array() == [f64(10), 20, 30, 40, 50, 60]
}

fn test_metadata_rejects_mismatched_element_size() ! {
	metadata := vtl.BufferMetadata{
		shape:        [1]
		strides:      [1]
		offset:       0
		element_size: 4
		mutable:      true
	}
	vtl.from_buffer_metadata([f64(1)], metadata) or {
		assert err.msg().contains('element size')
		return
	}
	assert false, 'mismatched element size should be rejected'
}

fn test_root_buffer_view_alias_exposes_storage_view() ! {
	view := buffer.contiguous([f64(1), 2, 3, 4], [2, 2])!
	assert root_view_shape(view) == [2, 2]
	assert view.as_borrowed_tensor()!.shape == [2, 2]
}
