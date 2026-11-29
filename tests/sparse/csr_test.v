module sparse_test

import vtl
import vtl.sparse

fn test_csr_from_dense_round_trip() ! {
	dense := vtl.from_array([f64(0), 3, 0, 0, 5, 0, 7, 0, 0], [3, 3])!
	csr := sparse.from_dense(dense)!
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
