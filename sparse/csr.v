module sparse

import vtl

// CsrTensor is a two-dimensional sparse tensor in compressed sparse row
// format. `row_ptr` has `rows + 1` entries; row i owns entries
// `[row_ptr[i], row_ptr[i + 1])`. Columns within a row are sorted and unique.
pub struct CsrTensor[T] {
pub:
	shape   []int
	row_ptr []int
	col_idx []int
	values  []T
}

// csr_from_dense builds a CSR tensor from a 2-D dense tensor, skipping zeros.
pub fn csr_from_dense[T](dense &vtl.Tensor[T]) !CsrTensor[T] {
	if dense.rank() != 2 {
		return error('csr: csr_from_dense requires a 2-D tensor')
	}
	mut entries := []Coordinate[T]{}
	for row in 0 .. dense.shape[0] {
		for column in 0 .. dense.shape[1] {
			value := dense.get[T]([row, column])
			if value != vtl.cast[T](0) {
				entries << Coordinate[T]{row, column, value}
			}
		}
	}
	return from_coordinates[T](dense.shape, entries)
}

// from_coo_arrays builds a CSR tensor from parallel COO arrays. Duplicate
// coordinates are summed; explicit zeros are retained.
pub fn from_coo_arrays[T](shape []int, rows []int, cols []int, values []T) !CsrTensor[T] {
	if shape.len != 2 {
		return error('csr: shape must be 2-D')
	}
	if shape[0] < 0 || shape[1] < 0 {
		return error('csr: shape dimensions must be non-negative')
	}
	if rows.len != cols.len || rows.len != values.len {
		return error('csr: rows, cols, and values must have the same length')
	}
	mut entries := []Coordinate[T]{len: rows.len}
	for i in 0 .. rows.len {
		if rows[i] < 0 || rows[i] >= shape[0] {
			return error('csr: row index ${rows[i]} is outside shape[0]')
		}
		if cols[i] < 0 || cols[i] >= shape[1] {
			return error('csr: column index ${cols[i]} is outside shape[1]')
		}
		entries[i] = Coordinate[T]{rows[i], cols[i], values[i]}
	}
	return from_coordinates[T](shape, entries)
}

struct Coordinate[T] {
	row    int
	column int
	value  T
}

fn from_coordinates[T](shape []int, entries []Coordinate[T]) !CsrTensor[T] {
	sorted := entries.sorted_with_compare(compare_coordinates[T])

	mut row_ptr := []int{len: shape[0] + 1, init: 0}
	mut col_idx := []int{}
	mut values := []T{}
	mut finalized := 0
	for entry in sorted {
		for row := finalized + 1; row <= entry.row; row++ {
			row_ptr[row] = col_idx.len
		}
		finalized = entry.row
		if col_idx.len > row_ptr[entry.row] && col_idx.last() == entry.column {
			values[values.len - 1] = values[values.len - 1] + entry.value
		} else {
			col_idx << entry.column
			values << entry.value
		}
	}
	for row := finalized + 1; row < row_ptr.len; row++ {
		row_ptr[row] = col_idx.len
	}

	tensor := CsrTensor[T]{ shape: shape.clone(), row_ptr: row_ptr, col_idx: col_idx, values: values }
	validate[T](tensor)!
	return tensor
}

fn compare_coordinates[T](a &Coordinate[T], b &Coordinate[T]) int {
	if a.row < b.row {
		return -1
	}
	if a.row > b.row {
		return 1
	}
	if a.column < b.column {
		return -1
	}
	if a.column > b.column {
		return 1
	}
	return 0
}

// validate checks all CSR invariants: shape, pointer monotonicity, column
// bounds and ordering, and storage lengths.
pub fn validate[T](t &CsrTensor[T]) ! {
	if t.shape.len != 2 || t.shape[0] < 0 || t.shape[1] < 0 {
		return error('csr: shape must be 2-D with non-negative dimensions')
	}
	if t.row_ptr.len != t.shape[0] + 1 || t.col_idx.len != t.values.len {
		return error('csr: storage arrays have inconsistent lengths')
	}
	if t.row_ptr[0] != 0 || t.row_ptr.last() != t.values.len {
		return error('csr: row_ptr must start at zero and end at nnz')
	}
	for row in 0 .. t.shape[0] {
		if t.row_ptr[row + 1] < t.row_ptr[row] {
			return error('csr: row_ptr must be non-decreasing')
		}
		if t.row_ptr[row] < 0 || t.row_ptr[row + 1] > t.values.len {
			return error('csr: row_ptr entries must be within [0, nnz]')
		}
	}
	for row in 0 .. t.shape[0] {
		mut previous := -1
		for k in t.row_ptr[row] .. t.row_ptr[row + 1] {
			column := t.col_idx[k]
			if column < 0 || column >= t.shape[1] {
				return error('csr: column index ${column} is out of bounds')
			}
			if column <= previous {
				return error('csr: column indices must be sorted and unique within a row')
			}
			previous = column
		}
	}
}

// nnz reports the number of stored values.
pub fn (t &CsrTensor[T]) nnz() int {
	return t.values.len
}

// to_dense expands the CSR tensor into a dense row-major tensor.
pub fn (t &CsrTensor[T]) to_dense() !&vtl.Tensor[T] {
	validate[T](t)!
	// int is 64-bit on some V builds, so max_int alone does not guard the
	// 32-bit dense-size and allocation-byte boundaries. Use max_i32 explicitly.
	elements := i64(t.shape[0]) * i64(t.shape[1])
	if elements > i64(max_i32) {
		return error('csr: shape overflows dense size')
	}
	if elements > i64(max_i32) / i64(sizeof(T)) {
		return error('csr: shape overflows dense allocation')
	}
	mut data := []T{len: t.shape[0] * t.shape[1], init: vtl.cast[T](0)}
	for row in 0 .. t.shape[0] {
		for k in t.row_ptr[row] .. t.row_ptr[row + 1] {
			// validate guarantees unique (row, column) pairs, so no summation
			// is needed here.
			data[row * t.shape[1] + t.col_idx[k]] = t.values[k]
		}
	}
	return vtl.from_array(data, t.shape.clone())
}
