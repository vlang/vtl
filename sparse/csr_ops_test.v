module sparse

import vtl

fn csr_test_fixture() !CsrTensor[f64] {
	return from_coo_arrays[f64]([3, 3], [0, 0, 1, 2, 2], [0, 2, 1, 0, 2], [1.0, 2.0, 3.0, 4.0,
		5.0])
}

fn csr_test_dense() !&vtl.Tensor[f64] {
	return vtl.from_array([1.0, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 0.0, 5.0], [3, 3])
}

fn assert_dense_equal(actual &vtl.Tensor[f64], expected []f64, shape []int) ! {
	assert actual.shape == shape
	for index in 0 .. expected.len {
		assert actual.get_nth[f64](index) == expected[index], 'mismatch at ${index}'
	}
}

fn test_csr_transpose_matches_dense_transpose() ! {
	a := csr_test_fixture()!
	transposed := a.transpose()!
	assert transposed.shape == [3, 3]
	dense := transposed.to_dense()!
	assert_dense_equal(dense, [1.0, 0.0, 4.0, 0.0, 3.0, 0.0, 2.0, 0.0, 5.0], [3, 3])!
}

fn test_csr_matmul_dense_matches_hand_product() ! {
	a := csr_test_fixture()!
	b := vtl.from_array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [3, 2])!
	product := a.matmul_dense(b)!
	assert_dense_equal(product, [11.0, 14.0, 9.0, 12.0, 29.0, 38.0], [3, 2])!
}

fn test_csr_matmul_csr_squares_fixture() ! {
	a := csr_test_fixture()!
	squared := a.matmul_csr(a)!
	dense := squared.to_dense()!
	assert_dense_equal(dense, [9.0, 0.0, 12.0, 0.0, 9.0, 0.0, 24.0, 0.0, 33.0], [3, 3])!
}

fn test_csr_add_sums_overlapping_coordinates() ! {
	a := csr_test_fixture()!
	b := from_coo_arrays[f64]([3, 3], [0, 1, 2], [0, 0, 2], [10.0, 1.0, 1.0])!
	sum := csr_add(a, b)!
	dense := sum.to_dense()!
	assert_dense_equal(dense, [11.0, 0.0, 2.0, 1.0, 3.0, 0.0, 4.0, 0.0, 6.0], [3, 3])!
}

fn test_csr_mul_is_elementwise() ! {
	a := csr_test_fixture()!
	product := csr_mul(a, a)!
	dense := product.to_dense()!
	assert_dense_equal(dense, [1.0, 0.0, 4.0, 0.0, 9.0, 0.0, 16.0, 0.0, 25.0], [3, 3])!
}

fn test_csr_reductions() ! {
	a := csr_test_fixture()!
	assert a.sum() == 15.0
	column_sums := a.sum_axis(0)!
	row_sums := a.sum_axis(1)!
	assert_dense_equal(column_sums, [5.0, 3.0, 7.0], [3])!
	assert_dense_equal(row_sums, [3.0, 3.0, 9.0], [3])!
}

fn test_csr_scale() ! {
	a := csr_test_fixture()!
	scaled := a.scale(2.0)!
	dense := scaled.to_dense()!
	original := csr_test_dense()!
	assert_dense_equal(dense, [2.0, 0.0, 4.0, 0.0, 6.0, 0.0, 8.0, 0.0, 10.0], [3, 3])!
	for index in 0 .. 9 {
		assert dense.get_nth[f64](index) == 2.0 * original.get_nth[f64](index)
	}
}

fn test_csr_coo_round_trip() ! {
	a := csr_test_fixture()!
	coo := a.to_coo()!
	round_trip := coo.to_csr()!
	assert round_trip.shape == a.shape
	assert round_trip.row_ptr == a.row_ptr
	assert round_trip.col_idx == a.col_idx
	assert round_trip.values == a.values
}

fn test_csr_add_rejects_shape_mismatch() ! {
	a := csr_test_fixture()!
	b := from_coo_arrays[f64]([2, 3], [0], [0], [1.0])!
	csr_add(a, b) or {
		assert err.msg().contains('equal shapes')
		return
	}
	assert false, 'shape mismatch should be rejected'
}

fn test_csr_matmul_rejects_inner_dimension_mismatch() ! {
	a := csr_test_fixture()!
	b := from_coo_arrays[f64]([2, 2], [0], [0], [1.0])!
	a.matmul_csr(b) or {
		assert err.msg().contains('inner dimensions')
		return
	}
	assert false, 'inner dimension mismatch should be rejected'
}

fn test_csr_sum_axis_rejects_invalid_axis() ! {
	a := csr_test_fixture()!
	a.sum_axis(2) or {
		assert err.msg().contains('axis 0 or 1')
		return
	}
	assert false, 'invalid axis should be rejected'
}
