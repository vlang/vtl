module sparse

import vtl

fn csr_dense_size_guard[T](shape []int) ! {
	elements := i64(shape[0]) * i64(shape[1])
	if elements > i64(max_i32) {
		return error('csr: shape overflows dense size')
	}
	if elements > i64(max_i32) / i64(sizeof(T)) {
		return error('csr: shape overflows dense allocation')
	}
}

// transpose returns the CSR transpose, swapping rows and columns.
pub fn (t &CsrTensor[T]) transpose() !CsrTensor[T] {
	validate[T](t)!
	return from_coo_arrays[T]([t.shape[1], t.shape[0]], t.col_idx, csr_row_indices[T](t),
		t.values)
}

fn csr_row_indices[T](t &CsrTensor[T]) []int {
	mut rows := []int{cap: t.values.len}
	for row in 0 .. t.shape[0] {
		for _ in t.row_ptr[row] .. t.row_ptr[row + 1] {
			rows << row
		}
	}
	return rows
}

// to_coo converts the CSR tensor to coordinate format.
pub fn (t &CsrTensor[T]) to_coo() !CooTensor[T] {
	validate[T](t)!
	return from_coo[T](t.shape, csr_row_indices[T](t), t.col_idx, t.values)
}

// to_csr converts the COO tensor to CSR format, summing duplicate coordinates.
pub fn (t &CooTensor[T]) to_csr() !CsrTensor[T] {
	return from_coo_arrays[T](t.shape, t.rows, t.cols, t.values)
}

// sum returns the sum of all stored values.
pub fn (t &CsrTensor[T]) sum() T {
	mut total := vtl.cast[T](0)
	for value in t.values {
		total += value
	}
	return total
}

// sum_axis reduces the CSR tensor along one axis and returns a dense tensor:
// axis 0 yields column sums with shape [columns], axis 1 yields row sums with
// shape [rows].
pub fn (t &CsrTensor[T]) sum_axis(axis int) !&vtl.Tensor[T] {
	validate[T](t)!
	if axis == 0 {
		mut result := []T{len: t.shape[1], init: vtl.cast[T](0)}
		for row in 0 .. t.shape[0] {
			for k in t.row_ptr[row] .. t.row_ptr[row + 1] {
				result[t.col_idx[k]] += t.values[k]
			}
		}
		return vtl.from_array(result, [t.shape[1]])
	}
	if axis == 1 {
		mut result := []T{len: t.shape[0], init: vtl.cast[T](0)}
		for row in 0 .. t.shape[0] {
			for k in t.row_ptr[row] .. t.row_ptr[row + 1] {
				result[row] += t.values[k]
			}
		}
		return vtl.from_array(result, [t.shape[0]])
	}
	return error('csr: sum_axis supports axis 0 or 1')
}

// scale multiplies every stored value by factor.
pub fn (t &CsrTensor[T]) scale(factor T) !CsrTensor[T] {
	validate[T](t)!
	mut values := []T{cap: t.values.len}
	for value in t.values {
		values << value * factor
	}
	return CsrTensor[T]{
		shape:   t.shape.clone()
		row_ptr: t.row_ptr.clone()
		col_idx: t.col_idx.clone()
		values:  values
	}
}

// csr_add adds two CSR tensors of equal shape. Duplicate coordinates are summed,
// so the result is canonical.
pub fn csr_add[T](a &CsrTensor[T], b &CsrTensor[T]) !CsrTensor[T] {
	validate[T](a)!
	validate[T](b)!
	if a.shape[0] != b.shape[0] || a.shape[1] != b.shape[1] {
		return error('csr: csr_add requires equal shapes')
	}
	mut rows := []int{cap: a.values.len + b.values.len}
	mut cols := []int{cap: a.values.len + b.values.len}
	mut values := []T{cap: a.values.len + b.values.len}
	for row in 0 .. a.shape[0] {
		for k in a.row_ptr[row] .. a.row_ptr[row + 1] {
			rows << row
			cols << a.col_idx[k]
			values << a.values[k]
		}
		for k in b.row_ptr[row] .. b.row_ptr[row + 1] {
			rows << row
			cols << b.col_idx[k]
			values << b.values[k]
		}
	}
	return from_coo_arrays[T](a.shape, rows, cols, values)
}

// csr_mul multiplies two CSR tensors elementwise. Coordinates present in only
// one operand contribute zero and are not stored.
pub fn csr_mul[T](a &CsrTensor[T], b &CsrTensor[T]) !CsrTensor[T] {
	validate[T](a)!
	validate[T](b)!
	if a.shape[0] != b.shape[0] || a.shape[1] != b.shape[1] {
		return error('csr: csr_mul requires equal shapes')
	}
	mut rows := []int{}
	mut cols := []int{}
	mut values := []T{}
	for row in 0 .. a.shape[0] {
		mut i := a.row_ptr[row]
		mut j := b.row_ptr[row]
		for i < a.row_ptr[row + 1] && j < b.row_ptr[row + 1] {
			if a.col_idx[i] == b.col_idx[j] {
				rows << row
				cols << a.col_idx[i]
				values << a.values[i] * b.values[j]
				i++
				j++
			} else if a.col_idx[i] < b.col_idx[j] {
				i++
			} else {
				j++
			}
		}
	}
	return from_coo_arrays[T](a.shape, rows, cols, values)
}

// matmul_dense multiplies the CSR matrix by a 2-D dense tensor and returns a
// dense result with shape [rows, other columns].
pub fn (t &CsrTensor[T]) matmul_dense(other &vtl.Tensor[T]) !&vtl.Tensor[T] {
	validate[T](t)!
	if other.rank() != 2 {
		return error('csr: matmul_dense requires a 2-D dense tensor')
	}
	if t.shape[1] != other.shape[0] {
		return error('csr: matmul inner dimensions do not match')
	}
	shape := [t.shape[0], other.shape[1]]
	csr_dense_size_guard[T](shape)!
	columns := other.shape[1]
	mut data := []T{len: shape[0] * columns, init: vtl.cast[T](0)}
	for row in 0 .. t.shape[0] {
		for k in t.row_ptr[row] .. t.row_ptr[row + 1] {
			source_column := t.col_idx[k]
			value := t.values[k]
			for column in 0 .. columns {
				data[row * columns + column] += value * other.get[T]([source_column, column])
			}
		}
	}
	return vtl.from_array(data, shape)
}

// matmul_csr multiplies two CSR matrices and returns a CSR product with shape
// [a rows, b columns]. Zero results are not stored.
pub fn (t &CsrTensor[T]) matmul_csr(other &CsrTensor[T]) !CsrTensor[T] {
	validate[T](t)!
	validate[T](other)!
	if t.shape[1] != other.shape[0] {
		return error('csr: matmul inner dimensions do not match')
	}
	columns := other.shape[1]
	mut rows := []int{}
	mut cols := []int{}
	mut values := []T{}
	mut accumulator := []T{len: columns, init: vtl.cast[T](0)}
	mut marker := []int{len: columns, init: -1}
	zero := vtl.cast[T](0)
	for row in 0 .. t.shape[0] {
		mut touched := []int{}
		for k in t.row_ptr[row] .. t.row_ptr[row + 1] {
			source_row := t.col_idx[k]
			left := t.values[k]
			for j in other.row_ptr[source_row] .. other.row_ptr[source_row + 1] {
				column := other.col_idx[j]
				if marker[column] != row {
					marker[column] = row
					accumulator[column] = zero
					touched << column
				}
				accumulator[column] += left * other.values[j]
			}
		}
		touched.sort()
		for column in touched {
			if accumulator[column] != zero {
				rows << row
				cols << column
				values << accumulator[column]
			}
		}
	}
	return from_coo_arrays[T]([t.shape[0], columns], rows, cols, values)
}
