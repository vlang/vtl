module sparse_test

import vtl
import vtl.sparse
import math.complex as vcomplex

fn test_csr_from_dense_round_trip() ! {
	dense := vtl.from_array([f64(0), 3, 0, 0, 5, 0, 7, 0, 0], [3, 3])!
	csr := sparse.csr_from_dense(dense)!
	assert csr.nnz() == 3
	assert csr.row_ptr == [0, 1, 2, 3]
	assert csr.col_idx == [1, 1, 0]
	assert csr.values == [f64(3), 5, 7]
	assert csr.to_dense()!.to_array() == dense.to_array()
}

fn test_csr_coalesces_duplicates_and_keeps_explicit_zeros() ! {
	csr := sparse.from_coo_arrays[f64]([2, 3], [1, 0, 1], [2, 1, 2], [2.0, 4.0, -1.0])!
	assert csr.nnz() == 2
	assert csr.row_ptr == [0, 1, 2]
	assert csr.col_idx == [1, 2]
	assert csr.values == [f64(4), 1]
	assert csr.to_dense()!.to_array() == [f64(0), 4, 0, 0, 0, 1]

	with_zero := sparse.from_coo_arrays[f64]([1, 2], [0, 0], [1, 0], [0.0, 0.0])!
	assert with_zero.nnz() == 2
	assert with_zero.to_dense()!.to_array() == [f64(0), 0]
}

fn test_csr_handles_empty_rows_and_zero_dimensions() ! {
	csr := sparse.from_coo_arrays[f64]([3, 2], [2], [0], [5.0])!
	assert csr.row_ptr == [0, 0, 0, 1]
	assert csr.to_dense()!.to_array() == [f64(0), 0, 0, 0, 5, 0]

	empty := sparse.from_coo_arrays[f64]([0, 3], [], [], [])!
	assert empty.nnz() == 0
	assert empty.to_dense()!.size == 0
}

fn test_csr_rejects_invalid_coordinates() ! {
	sparse.from_coo_arrays[f64]([2, 2], [2], [0], [1.0]) or {
		assert err.msg().contains('outside shape[0]')
		return
	}
	assert false, 'out-of-range row should be rejected'
}

fn test_csr_validate_rejects_bad_storage() ! {
	bad := sparse.CsrTensor[f64]{
		shape:   [2, 2]
		row_ptr: [0, 2, 1]
		col_idx: [0, 1]
		values:  [f64(1), 2]
	}
	sparse.validate(bad) or {
		assert err.msg().contains('row_ptr')
		return
	}
	assert false, 'non-monotonic row_ptr should be rejected'
}

fn test_csr_validate_rejects_unsorted_columns() ! {
	bad := sparse.CsrTensor[f64]{
		shape:   [1, 3]
		row_ptr: [0, 2]
		col_idx: [2, 1]
		values:  [f64(1), 2]
	}
	sparse.validate(bad) or {
		assert err.msg().contains('sorted and unique')
		return
	}
	assert false, 'unsorted columns should be rejected'
}

fn test_csr_validate_checks_row_ptr_bounds_before_traversal() ! {
	bad := sparse.CsrTensor[f64]{
		shape:   [2, 3]
		row_ptr: [0, 3, 2]
		col_idx: [1, 2]
		values:  [f64(1), 2]
	}
	sparse.validate(bad) or {
		assert err.msg().contains('row_ptr')
		return
	}
	assert false, 'decreasing row_ptr must be rejected before reading columns'
}

fn test_csr_to_dense_rejects_row_ptr_out_of_bounds() ! {
	bad := sparse.CsrTensor[f64]{
		shape:   [2, 3]
		row_ptr: [0, 3, 2]
		col_idx: [1, 2]
		values:  [f64(1), 2]
	}
	bad.to_dense() or {
		assert err.msg().contains('row_ptr')
		return
	}
	assert false, 'to_dense must reject a row_ptr interval beyond nnz'
}

fn test_csr_from_dense_supports_complex_values() ! {
	dense := vtl.from_array([
		vcomplex.Complex{ re: 1, im: 2 }
		vcomplex.Complex{}
		vcomplex.Complex{ re: -3, im: 4 },
	], [3])!
	csr := sparse.csr_from_dense(dense.reshape([1, 3])!)!
	assert csr.nnz() == 2
	assert csr.values == [vcomplex.Complex{ re: 1, im: 2 }, vcomplex.Complex{ re: -3, im: 4 }]
	assert csr.to_dense()!.to_array() == dense.to_array()
}

fn test_csr_to_dense_rejects_shape_product_overflow() ! {
	huge := sparse.CsrTensor[f64]{
		shape:   [2, 1_500_000_000]
		row_ptr: [0, 0, 0]
		col_idx: []
		values:  []f64{}
	}
	huge.to_dense() or {
		assert err.msg().contains('overflow')
		return
	}
	assert false, 'overflowing dense shape should be rejected'
}

fn test_csr_to_dense_rejects_dense_allocation_overflow() ! {
	huge := sparse.CsrTensor[f64]{
		shape:   [2, 1_000_000_000]
		row_ptr: [0, 0, 0]
		col_idx: []
		values:  []f64{}
	}
	huge.to_dense() or {
		assert err.msg().contains('overflow')
		return
	}
	assert false, 'overflowing dense allocation should be rejected'
}

fn test_csr_coalescing_keeps_duplicate_accumulation_order() ! {
	csr := sparse.from_coo_arrays[f64]([1, 1], [0, 0, 0], [0, 0, 0], [1e16, -1e16, 1.0])!
	assert csr.values == [f64(1)]
}

fn test_csr_from_coo_arrays_sorts_large_unordered_input() ! {
	n := 20000
	mut rows := []int{len: n}
	mut cols := []int{len: n}
	mut values := []f64{len: n}
	for i in 0 .. n {
		rows[i] = i % 4
		cols[i] = n - 1 - i
		values[i] = f64(i + 1)
	}

	csr := sparse.from_coo_arrays[f64]([4, n], rows, cols, values)!

	assert csr.nnz() == n
	assert csr.row_ptr == [0, n / 4, n / 2, 3 * n / 4, n]
	for row in 0 .. 4 {
		mut expected_col := 3 - row
		for k in csr.row_ptr[row] .. csr.row_ptr[row + 1] {
			assert csr.col_idx[k] == expected_col
			original := row + 4 * (n / 4 - 1 - (k - csr.row_ptr[row]))
			assert csr.values[k] == f64(original + 1)
			expected_col += 4
		}
	}
}
