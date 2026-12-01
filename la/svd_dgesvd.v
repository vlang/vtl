module la

import vsl.lapack.lapack64

// matrix_svd_dgesvd runs lapack64.dgesvd on the transpose view of the
// row-major input: a row-major rows x columns matrix is the column-major
// columns x rows matrix B = A^T, and B = Ub S Vbt gives A = Vb S Ubt. The
// column-major Vbt buffer is byte-for-byte the row-major U of A and the
// column-major Ub buffer is the row-major V^T of A, so no copies are needed.
//
// dgesvd copies and scans its input for non-finite values itself and leaves
// the matrix unchanged for the job codes used here, so the caller's buffer is
// passed through without a validation pass or defensive clone.
fn matrix_svd_dgesvd(mut data []f64, rows int, columns int, full bool) !SvdFactors {
	k := if rows < columns { rows } else { columns }
	u_columns := if full { rows } else { k }
	vt_rows := if full { columns } else { k }
	mut values := []f64{len: k}
	// Ub is columns x vt_rows (ld columns); Vbt is u_columns x rows (ld u_columns).
	mut ub := []f64{len: columns * vt_rows}
	mut vbt := []f64{len: u_columns * rows}
	job := if full { lapack64.SVDJob.svd_all } else { lapack64.SVDJob.svd_store }
	info := lapack64.dgesvd(job, job, columns, rows, mut data, columns, values, mut ub, columns,
		mut vbt, u_columns, []f64{len: 1})
	if info == -4 {
		return error('input values must be finite')
	}
	if info != 0 {
		return error('dgesvd info=${info}')
	}
	return SvdFactors{ values: values, u: vbt, vt: ub }
}

// matrix_svd_dgesdd is matrix_svd_dgesvd with VSL's divide and conquer driver
// (lapack64.dgesdd), which is faster than dgesvd whenever vectors are wanted
// (#729). It uses the same transpose view and leaves the input unchanged for
// the svd_all and svd_store job codes, so a failed call can be retried with
// dgesvd on the same buffer.
fn matrix_svd_dgesdd(mut data []f64, rows int, columns int, full bool) !SvdFactors {
	k := if rows < columns { rows } else { columns }
	u_columns := if full { rows } else { k }
	vt_rows := if full { columns } else { k }
	mut values := []f64{len: k}
	// Ub is columns x vt_rows (ld columns); Vbt is u_columns x rows (ld u_columns).
	mut ub := []f64{len: columns * vt_rows}
	mut vbt := []f64{len: u_columns * rows}
	job := if full { lapack64.SVDJob.svd_all } else { lapack64.SVDJob.svd_store }
	info := lapack64.dgesdd(job, columns, rows, mut data, columns, values, mut ub, columns, mut
		vbt, u_columns)
	if info == -4 {
		return error('input values must be finite')
	}
	if info != 0 {
		return error('dgesdd info=${info}')
	}
	return SvdFactors{ values: values, u: vbt, vt: ub }
}
