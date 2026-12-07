module la

import vsl.lapack.lapack64

// Smallest min(rows, columns) routed through VSL's pure V dgesvd. dgesvd beat
// the Jacobi kernel at every measured size (16..512, #729), so the crossover is
// zero; Jacobi remains the fallback for non-convergence.
const dgesvd_min_dimension = 0
const dgesvd_values_min_dimension = 0

// matrix_svd_f64 uses VSL's pure V dgesdd (divide and conquer), falls back to
// dgesvd (Householder bidiagonalization and implicit-shift QR) when dgesdd
// reports non-convergence, and finally to the one-sided Jacobi kernel.
fn matrix_svd_f64(mut data []f64, rows int, columns int, full bool) !SvdFactors {
	k := if rows < columns { rows } else { columns }
	if k >= dgesvd_min_dimension {
		if factors := matrix_svd_dgesdd(mut data, rows, columns, full) {
			return factors
		}
		if factors := matrix_svd_dgesvd(mut data, rows, columns, full) {
			return factors
		}
	}
	return matrix_svd_jacobi(data, rows, columns, full)
}

// matrix_singular_values_dgesvd computes values only with VSL's pure V
// dgesvd (dqds path) on column-major rows x columns data. An error means the
// caller should use the Jacobi fallback.
fn matrix_singular_values_dgesvd(data []f64, rows int, columns int) ![]f64 {
	k := if rows < columns { rows } else { columns }
	if k < dgesvd_values_min_dimension {
		return error('below dgesvd crossover')
	}
	mut input := data.clone()
	mut values := []f64{len: k}
	mut none_u := []f64{len: 1}
	mut none_vt := []f64{len: 1}
	info := lapack64.dgesvd(.svd_none, .svd_none, rows, columns, mut input, rows, values, mut
		none_u, 1, mut none_vt, 1, []f64{len: 1})
	if info != 0 {
		return error('dgesvd info=${info}')
	}
	return values
}
