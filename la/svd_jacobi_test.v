module la

import math

// Previous (three-dot-products-per-pair) one-sided Jacobi kernel, kept as the
// oracle for the optimized matrix_svd_tall (#729).
fn reference_svd_tall(data []f64, rows int, columns int, full bool) !SvdFactors {
	mut scale := 0.0
	for value in data {
		if math.is_nan(value) || math.is_inf(value, 0) {
			return error('input values must be finite')
		}
		scale = math.max(scale, math.abs(value))
	}
	u_columns := if full { rows } else { columns }
	if scale == 0 {
		u := orthogonal_completion([]f64{len: rows * columns}, rows, columns, u_columns)
		vt := identity_f64(columns)
		return SvdFactors{ values: []f64{len: columns}, u: u, vt: vt }
	}
	mut work := []f64{len: rows * columns}
	for row in 0 .. rows {
		for column in 0 .. columns {
			work[column * rows + row] = data[row * columns + column] / scale
		}
	}
	mut right := identity_f64(columns)
	mut converged := false
	for _ in 0 .. 100 {
		mut rotated := false
		for p in 0 .. columns {
			for q in p + 1 .. columns {
				mut alpha := 0.0
				mut beta := 0.0
				mut gamma := 0.0
				for row in 0 .. rows {
					x := work[p * rows + row]
					y := work[q * rows + row]
					alpha += x * x
					beta += y * y
					gamma += x * y
				}
				if gamma == 0 || math.abs(gamma) <= 1e-14 * math.sqrt(alpha * beta) {
					continue
				}
				zeta := (beta - alpha) / (2 * gamma)
				mut tangent := 1.0 / (math.abs(zeta) + math.sqrt(1 + zeta * zeta))
				if zeta < 0 {
					tangent = -tangent
				}
				cosine := 1 / math.sqrt(1 + tangent * tangent)
				sine := cosine * tangent
				for row in 0 .. rows {
					p_index := p * rows + row
					q_index := q * rows + row
					x := work[p_index]
					y := work[q_index]
					work[p_index] = cosine * x - sine * y
					work[q_index] = sine * x + cosine * y
				}
				for row in 0 .. columns {
					p_index := p * columns + row
					q_index := q * columns + row
					x := right[p_index]
					y := right[q_index]
					right[p_index] = cosine * x - sine * y
					right[q_index] = sine * x + cosine * y
				}
				rotated = true
			}
		}
		if !rotated {
			converged = true
			break
		}
	}
	if !converged {
		return error('one-sided Jacobi SVD did not converge after 100 sweeps')
	}
	mut values := []f64{len: columns}
	mut order := []int{len: columns}
	for column in 0 .. columns {
		mut norm_squared := 0.0
		for row in 0 .. rows {
			value := work[column * rows + row]
			norm_squared += value * value
		}
		values[column] = math.sqrt(norm_squared) * scale
		order[column] = column
	}
	for i in 0 .. columns {
		for j in i + 1 .. columns {
			if values[order[j]] > values[order[i]] {
				order[i], order[j] = order[j], order[i]
			}
		}
	}
	mut sorted_values := []f64{len: columns}
	mut sorted_u := []f64{len: rows * columns}
	mut sorted_vt := []f64{len: columns * columns}
	for output_column, source_column in order {
		sigma := values[source_column]
		sorted_values[output_column] = sigma
		for row in 0 .. rows {
			sorted_u[row * columns + output_column] = if sigma == 0 {
				0
			} else {
				work[source_column * rows + row] / (sigma / scale)
			}
		}
		for column in 0 .. columns {
			sorted_vt[output_column * columns + column] = right[source_column * columns + column]
		}
	}
	sorted_u = orthogonal_completion(sorted_u, rows, columns, u_columns)
	return SvdFactors{ values: sorted_values, u: sorted_u, vt: sorted_vt }
}

fn jacobi_matrix(rows int, columns int, seed int) []f64 {
	mut data := []f64{len: rows * columns}
	for row in 0 .. rows {
		for column in 0 .. columns {
			data[row * columns + column] = f64((row * 17 + column * 13 + seed * 7) % 997 + 1) / 997.0 - 0.4
		}
	}
	return data
}

fn check_against_reference(data []f64, rows int, columns int, full bool) ! {
	fast := matrix_svd_tall(data, rows, columns, full)!
	slow := reference_svd_tall(data, rows, columns, full)!
	assert fast.values.len == slow.values.len
	mut top := 0.0
	for value in slow.values {
		top = math.max(top, value)
	}
	for i, value in slow.values {
		assert math.abs(fast.values[i] - value) <= 1e-12 * math.max(top, 1e-300) + 1e-300
	}
	u_columns := if full { rows } else { columns }
	// U S V^T reconstruction and orthogonality of U and V.
	mut worst := 0.0
	for row in 0 .. rows {
		for column in 0 .. columns {
			mut sum := 0.0
			for k in 0 .. columns {
				sum += fast.u[row * u_columns + k] * fast.values[k] * fast.vt[k * columns + column]
			}
			worst = math.max(worst, math.abs(sum - data[row * columns + column]))
		}
	}
	assert worst <= 1e-12 * math.max(top, 1.0)
	for i in 0 .. columns {
		for j in 0 .. columns {
			mut vv := 0.0
			for c in 0 .. columns {
				vv += fast.vt[i * columns + c] * fast.vt[j * columns + c]
			}
			assert math.abs(vv - if i == j { 1.0 } else { 0.0 }) <= 1e-12
		}
	}
	for i in 0 .. u_columns {
		for j in 0 .. u_columns {
			mut uu := 0.0
			for r in 0 .. rows {
				uu += fast.u[r * u_columns + i] * fast.u[r * u_columns + j]
			}
			assert math.abs(uu - if i == j { 1.0 } else { 0.0 }) <= 1e-10
		}
	}
}

fn test_jacobi_matches_reference_square_and_tall() ! {
	for shape in [[1, 1], [2, 2], [8, 8], [16, 16], [33, 33], [64, 64], [40, 7], [60, 5], [37,
		30]] {
		check_against_reference(jacobi_matrix(shape[0], shape[1], 3), shape[0], shape[1],
			false)!
	}
	check_against_reference(jacobi_matrix(12, 5, 1), 12, 5, true)!
}

fn test_jacobi_single_column_and_row() ! {
	check_against_reference(jacobi_matrix(9, 1, 2), 9, 1, false)!
	check_against_reference(jacobi_matrix(1, 1, 2), 1, 1, true)!
	// 1 x n goes through the wide path of matrix_svd_f64.
	wide := jacobi_matrix(1, 9, 2)
	mut wide_input := wide.clone()
	factors := matrix_svd_f64(mut wide_input, 1, 9, false)!
	mut norm := 0.0
	for value in wide {
		norm += value * value
	}
	assert math.abs(factors.values[0] - math.sqrt(norm)) <= 1e-12
}

fn test_jacobi_wide_via_transpose() ! {
	rows, columns := 6, 25
	data := jacobi_matrix(rows, columns, 5)
	mut input := data.clone()
	factors := matrix_svd_f64(mut input, rows, columns, false)!
	for row in 0 .. rows {
		for column in 0 .. columns {
			mut sum := 0.0
			for k in 0 .. rows {
				sum += factors.u[row * rows + k] * factors.values[k] * factors.vt[k * columns + column]
			}
			assert math.abs(sum - data[row * columns + column]) <= 1e-12
		}
	}
}

fn test_jacobi_rank_deficient() ! {
	rows, columns := 30, 8
	mut data := jacobi_matrix(rows, columns, 4)
	// Columns 5..7 are linear combinations of the first columns: rank 5.
	for row in 0 .. rows {
		data[row * columns + 5] = data[row * columns + 0] + 2 * data[row * columns + 1]
		data[row * columns + 6] = data[row * columns + 2] - data[row * columns + 3]
		data[row * columns + 7] = 0
	}
	check_against_reference(data, rows, columns, false)!
	check_against_reference(data, rows, columns, true)!
	fast := matrix_svd_tall(data, rows, columns, false)!
	assert fast.values[columns - 1] <= 1e-12 * fast.values[0]
}

fn test_jacobi_near_duplicate_singular_values() ! {
	rows, columns := 24, 6
	mut data := []f64{len: rows * columns}
	// Orthogonal-ish scaled columns with nearly equal scales.
	base := jacobi_matrix(rows, columns, 9)
	for row in 0 .. rows {
		for column in 0 .. columns {
			data[row * columns + column] = base[row * columns + column] * (1.0 + 1e-9 * f64(column))
		}
	}
	check_against_reference(data, rows, columns, false)!
	// Exactly repeated singular values: identity.
	mut ident := []f64{len: 25}
	for i in 0 .. 5 {
		ident[i * 5 + i] = 1
	}
	fast := matrix_svd_tall(ident, 5, 5, false)!
	for value in fast.values {
		assert math.abs(value - 1.0) <= 1e-14
	}
}

// Invariants of the pure V dgesvd route (#729), checked against the Jacobi kernel.
fn check_dgesvd_route(data []f64, rows int, columns int, full bool) ! {
	check_svd_driver(data, rows, columns, full, false)!
	check_svd_driver(data, rows, columns, full, true)!
}

// check_svd_driver runs the dgesvd (divide == false) or dgesdd (divide == true)
// route and verifies its invariants against the Jacobi kernel.
fn check_svd_driver(data []f64, rows int, columns int, full bool, divide bool) ! {
	mut input := data.clone()
	fast := if divide {
		matrix_svd_dgesdd(mut input, rows, columns, full)!
	} else {
		matrix_svd_dgesvd(mut input, rows, columns, full)!
	}
	assert input == data // the route must not modify its input
	k := if rows < columns { rows } else { columns }
	jac := matrix_svd_jacobi(data, rows, columns, full)!
	assert fast.values.len == k
	mut top := 0.0
	for value in jac.values {
		top = math.max(top, value)
	}
	for i, value in jac.values {
		assert math.abs(fast.values[i] - value) <= 1e-12 * math.max(top, 1e-300) + 1e-300
		if i > 0 {
			assert fast.values[i] <= fast.values[i - 1]
		}
	}
	u_columns := if full { rows } else { k }
	vt_rows := if full { columns } else { k }
	assert fast.u.len == rows * u_columns
	assert fast.vt.len == vt_rows * columns
	mut worst := 0.0
	for row in 0 .. rows {
		for column in 0 .. columns {
			mut sum := 0.0
			for j in 0 .. k {
				sum += fast.u[row * u_columns + j] * fast.values[j] * fast.vt[j * columns + column]
			}
			worst = math.max(worst, math.abs(sum - data[row * columns + column]))
		}
	}
	assert worst <= 1e-12 * math.max(top, 1.0)
	for i in 0 .. vt_rows {
		for j in 0 .. vt_rows {
			mut vv := 0.0
			for c in 0 .. columns {
				vv += fast.vt[i * columns + c] * fast.vt[j * columns + c]
			}
			assert math.abs(vv - if i == j { 1.0 } else { 0.0 }) <= 1e-12
		}
	}
	for i in 0 .. u_columns {
		for j in 0 .. u_columns {
			mut uu := 0.0
			for r in 0 .. rows {
				uu += fast.u[r * u_columns + i] * fast.u[r * u_columns + j]
			}
			assert math.abs(uu - if i == j { 1.0 } else { 0.0 }) <= 1e-12
		}
	}
	// Values-only agrees too (column-major input).
	mut col_major := []f64{len: rows * columns}
	for row in 0 .. rows {
		for column in 0 .. columns {
			col_major[column * rows + row] = data[row * columns + column]
		}
	}
	only := matrix_singular_values_dgesvd(col_major, rows, columns) or { return }
	for i, value in jac.values {
		assert math.abs(only[i] - value) <= 1e-12 * math.max(top, 1e-300) + 1e-300
	}
}

fn test_dgesvd_route_shapes() ! {
	for shape in [[1, 1], [2, 2], [8, 8], [16, 16], [33, 33], [64, 64], [40, 7], [60, 5], [37,
		30], [7, 40], [5, 60], [1, 9], [9, 1], [30, 37]] {
		for full in [false, true] {
			check_dgesvd_route(jacobi_matrix(shape[0], shape[1], 3), shape[0], shape[1],
				full)!
		}
	}
}

fn test_dgesvd_route_rank_deficient() ! {
	rows, columns := 30, 8
	mut data := jacobi_matrix(rows, columns, 4)
	for row in 0 .. rows {
		data[row * columns + 5] = data[row * columns + 0] + 2 * data[row * columns + 1]
		data[row * columns + 6] = data[row * columns + 2] - data[row * columns + 3]
		data[row * columns + 7] = 0
	}
	check_dgesvd_route(data, rows, columns, false)!
	check_dgesvd_route(data, rows, columns, true)!
	// Wide rank-deficient via the transposed layout.
	mut wide := []f64{len: rows * columns}
	for row in 0 .. rows {
		for column in 0 .. columns {
			wide[column * rows + row] = data[row * columns + column]
		}
	}
	check_dgesvd_route(wide, columns, rows, true)!
}

fn test_dgesvd_route_near_duplicate_and_special() ! {
	rows, columns := 24, 6
	base := jacobi_matrix(rows, columns, 9)
	mut data := []f64{len: rows * columns}
	for row in 0 .. rows {
		for column in 0 .. columns {
			data[row * columns + column] = base[row * columns + column] * (1.0 + 1e-9 * f64(column))
		}
	}
	check_dgesvd_route(data, rows, columns, false)!
	mut ident := []f64{len: 25}
	for i in 0 .. 5 {
		ident[i * 5 + i] = 1
	}
	check_dgesvd_route(ident, 5, 5, true)!
	check_dgesvd_route([]f64{len: 20}, 5, 4, true)!
	mut bad := [1.0, math.nan(), 2.0, 3.0]
	mut bad_divide := [1.0, math.nan(), 3.0, 4.0]
	if _ := matrix_svd_dgesdd(mut bad_divide, 2, 2, false) {
		assert false, 'dgesdd must reject non-finite input'
	}
	if _ := matrix_svd_dgesvd(mut bad, 2, 2, false) {
		assert false
	}
}

fn test_dispatch_matches_jacobi() ! {
	data := jacobi_matrix(20, 12, 6)
	mut dispatch_input := data.clone()
	via_dispatch := matrix_svd_f64(mut dispatch_input, 20, 12, false)!
	jac := matrix_svd_jacobi(data, 20, 12, false)!
	for i, value in jac.values {
		assert math.abs(via_dispatch.values[i] - value) <= 1e-12
	}
}
