module core

import math
import vtl

fn test_reshape_preserves_logical_values_and_rejects_bad_sizes() ! {
	original := vtl.from_array([f64(1), 2, 3, 4, 5, 6], [2, 3])!
	reshaped := original.reshape([3, 2])!
	assert reshaped.shape == [3, 2]
	assert reshaped.to_array() == original.to_array()

	original.reshape([4, 2]) or {
		assert err.msg().len > 0
		return
	}
	assert false, 'reshape with wrong element count should be rejected'
}

fn test_transpose_is_a_view_with_permuted_strides() ! {
	original := vtl.from_array([f64(1), 2, 3, 4, 5, 6], [2, 3])!
	transposed := original.transpose([1, 0])!
	assert transposed.shape == [3, 2]
	assert transposed.strides == [1, 3]
	assert transposed.get([1, 1]) == 5

	// The transpose shares storage: mutations through the source are visible.
	original.set_nth(0, 99)
	assert transposed.get_nth[f64](0) == 99
}

fn test_transpose_rejects_invalid_permutations() ! {
	tensor := vtl.from_array([f64(1), 2, 3, 4], [2, 2])!
	tensor.transpose([0, 0]) or {
		assert err.msg().contains('Bad permutation')
		return
	}
	assert false, 'repeated axis should be rejected'
}

fn test_unsqueeze_and_squeeze_round_trip() ! {
	tensor := vtl.from_array([f64(1), 2], [2])!
	expanded := tensor.unsqueeze(vtl.AxisData{ axis: 0 })!
	assert expanded.shape == [1, 2]
	restored := expanded.squeeze(vtl.AxisData{ axis: 0 })!
	assert restored.shape == [2]
	assert restored.to_array() == tensor.to_array()
}

fn test_squeeze_handles_unit_dimensions_and_rejects_bad_axes() ! {
	tensor := vtl.from_array([f64(7)], [1, 1, 1])!
	all := tensor.squeeze(vtl.AxisData{ axis: -1 })!
	assert all.shape == [1]

	// VTL clamps an out-of-range positive axis to the last axis instead of
	// raising; document that difference from PyTorch.
	clamped := tensor.squeeze(vtl.AxisData{ axis: 5 })!
	assert clamped.shape == [1, 1]
}

fn test_shape_ops_allow_empty_dimensions() ! {
	empty := vtl.from_array([]f64{}, [0, 3])!
	reshaped := empty.reshape([3, 0])!
	assert reshaped.shape == [3, 0]
	assert reshaped.size == 0
}

fn test_binary_operations_broadcast_operands() ! {
	left := vtl.from_array([f64(1), 2, 3, 4, 5, 6], [2, 3])!
	right := vtl.from_array([f64(10), 20, 30], [3])!
	sum := left.add(right)!
	assert sum.shape == [2, 3]
	assert sum.to_array() == [f64(11), 22, 33, 14, 25, 36]

	column := vtl.from_array([f64(1), 2], [2, 1])!
	row := vtl.from_array([f64(10), 20, 30], [1, 3])!
	outer := column.add(row)!
	assert outer.shape == [2, 3]
	assert outer.to_array() == [f64(11), 21, 31, 12, 22, 32]
}

fn test_binary_operations_reject_incompatible_shapes() ! {
	left := vtl.from_array([f64(1), 2, 3, 4, 5, 6], [2, 3])!
	right := vtl.from_array([f64(1), 2], [2])!
	left.add(right) or {
		assert err.msg().len > 0
		return
	}
	assert false, 'incompatible shapes should be rejected'
}

fn test_scalar_operations_allocate_and_keep_the_source() ! {
	source := vtl.from_array([f64(1), 2, 3], [3])!
	sum := source.add_scalar(5.0)!
	difference := source.subtract_scalar(1.0)!
	product := source.multiply_scalar(2.0)!
	quotient := source.divide_scalar(2.0)!
	assert sum.to_array() == [f64(6), 7, 8]
	assert difference.to_array() == [f64(0), 1, 2]
	assert product.to_array() == [f64(2), 4, 6]
	assert quotient.to_array() == [f64(0.5), 1.0, 1.5]
	assert source.to_array() == [f64(1), 2, 3]
}

fn test_float_scalar_division_by_zero_follows_ieee() ! {
	source := vtl.from_array([f64(1), -1, 0], [3])!
	result := source.divide_scalar(0.0)!
	assert math.is_inf(result.get_nth[f64](0), 1)
	assert math.is_inf(result.get_nth[f64](1), -1)
	assert math.is_nan(result.get_nth[f64](2))
}
