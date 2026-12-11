module la

import math
import math.complex as vcomplex
import vtl

fn complex_decomposition_is_finite(value vcomplex.Complex) bool {
	return !math.is_nan(value.re) && !math.is_nan(value.im) && !math.is_inf(value.re, 0)
		&& !math.is_inf(value.im, 0)
}

fn complex_matrix_values(a &vtl.Tensor[vcomplex.Complex]) ![][]vcomplex.Complex {
	rows := a.shape[0]
	columns := a.shape[1]
	mut values := [][]vcomplex.Complex{len: rows, init: []vcomplex.Complex{len: columns}}
	for row in 0 .. rows {
		for column in 0 .. columns {
			value := a.get[vcomplex.Complex]([row, column])
			if !complex_decomposition_is_finite(value) {
				return error('complex decomposition requires finite matrix values')
			}
			values[row][column] = value
		}
	}
	return values
}

// cholesky_complex computes the Cholesky factorization A = L * L^H of a
// Hermitian positive-definite complex128 matrix. L is lower triangular with a
// real positive diagonal.
//
// The input must be a finite square matrix that is Hermitian within a
// magnitude-relative tolerance. A non-Hermitian, non-positive-definite, or
// non-finite matrix returns an error.
pub fn cholesky_complex(a &vtl.Tensor[vcomplex.Complex]) !&vtl.Tensor[vcomplex.Complex] {
	a.assert_square_matrix()!
	n := a.shape[0]
	values := complex_matrix_values(a)!
	mut scale := 0.0
	for row in 0 .. n {
		for column in 0 .. n {
			scale = math.max(scale, values[row][column].abs())
		}
	}
	hermitian_tolerance := 1e-12 * math.max(1.0, scale)
	for row in 0 .. n {
		for column in 0 .. row {
			difference := values[row][column] - values[column][row].conjugate()
			if difference.abs() > hermitian_tolerance {
				return error('cholesky_complex: matrix is not Hermitian')
			}
		}
	}

	mut lower := [][]vcomplex.Complex{len: n, init: []vcomplex.Complex{len: n}}
	for row in 0 .. n {
		for column in 0 .. row + 1 {
			mut sum := values[row][column]
			for k in 0 .. column {
				sum -= lower[row][k] * lower[column][k].conjugate()
			}
			if row == column {
				imaginary_tolerance := 1e-12 * math.max(1.0, math.abs(sum.re))
				if sum.re <= 0.0 || math.abs(sum.im) > imaginary_tolerance {
					return error('cholesky_complex: matrix is not positive definite')
				}
				lower[row][column] = vcomplex.Complex{
					re: math.sqrt(sum.re)
				}
			} else {
				diagonal := lower[column][column].re
				if diagonal == 0.0 {
					return error('cholesky_complex: matrix is not positive definite')
				}
				lower[row][column] = sum / lower[column][column]
			}
		}
	}
	return vtl.from_2d[vcomplex.Complex](lower)!
}

// lu_complex computes the LU factorization with partial pivoting P * A = L * U
// of a complex128 matrix. Returns (L, U, piv) where L is unit lower triangular
// with shape [m, min(m, n)], U is upper triangular with shape [min(m, n), n],
// and piv holds the zero-based pivot row indices with length min(m, n).
//
// Non-finite input returns an error. A singular matrix is factored as far as
// the elimination reaches; the zero pivot column is left untouched.
pub fn lu_complex(a &vtl.Tensor[vcomplex.Complex]) !(&vtl.Tensor[vcomplex.Complex], &vtl.Tensor[vcomplex.Complex], &vtl.Tensor[int]) {
	a.assert_matrix()!
	rows := a.shape[0]
	columns := a.shape[1]
	min_dimension := if rows < columns { rows } else { columns }
	mut values := complex_matrix_values(a)!
	mut pivots := []int{len: min_dimension}
	for k in 0 .. min_dimension {
		mut pivot := k
		mut pivot_magnitude := values[k][k].abs()
		for row in k + 1 .. rows {
			magnitude := values[row][k].abs()
			if magnitude > pivot_magnitude {
				pivot = row
				pivot_magnitude = magnitude
			}
		}
		pivots[k] = pivot
		if pivot_magnitude == 0.0 {
			continue
		}
		if pivot != k {
			for column in 0 .. columns {
				values[k][column], values[pivot][column] = values[pivot][column], values[k][column]
			}
		}
		pivot_value := values[k][k]
		for row in k + 1 .. rows {
			factor := values[row][k] / pivot_value
			values[row][k] = factor
			for column in k + 1 .. columns {
				values[row][column] -= factor * values[k][column]
			}
		}
	}

	mut lower := [][]vcomplex.Complex{len: rows, init: []vcomplex.Complex{len: min_dimension}}
	for row in 0 .. rows {
		for column in 0 .. min_dimension {
			if row == column {
				lower[row][column] = vcomplex.Complex{
					re: 1.0
				}
			} else if row > column {
				lower[row][column] = values[row][column]
			}
		}
	}
	mut upper := [][]vcomplex.Complex{len: min_dimension, init: []vcomplex.Complex{len: columns}}
	for row in 0 .. min_dimension {
		for column in row .. columns {
			upper[row][column] = values[row][column]
		}
	}
	return vtl.from_2d[vcomplex.Complex](lower)!, vtl.from_2d[vcomplex.Complex](upper)!, vtl.from_1d(pivots)!
}
