module la

import math
import math.complex as vcomplex
import vtl

// qr_complex computes the reduced QR factorization of a complex matrix.
// `q` has shape [m, n] with orthonormal columns and `r` is upper triangular
// with shape [n, n], so `input` is reconstructed as q * r.
//
// The implementation uses modified Gram-Schmidt with complex inner products
// (conjugate transpose of the left operand). Linearly dependent columns are
// rejected rather than producing a rank-deficient unitary factor.
pub fn qr_complex(input &vtl.Tensor[vcomplex.Complex]) !(&vtl.Tensor[vcomplex.Complex], &vtl.Tensor[vcomplex.Complex]) {
	if input.rank() != 2 {
		return error('qr_complex: input must be a 2-D tensor')
	}
	rows := input.shape[0]
	columns := input.shape[1]
	if rows == 0 || columns == 0 {
		return error('qr_complex: empty matrices are not supported')
	}
	if rows < columns {
		return error('qr_complex: require rows >= columns for reduced QR')
	}

	mut q_data := []vcomplex.Complex{len: rows * columns, init: vcomplex.Complex{}}
	mut r_data := []vcomplex.Complex{len: columns * columns, init: vcomplex.Complex{}}

	for j in 0 .. columns {
		mut column := []vcomplex.Complex{len: rows}
		for k in 0 .. rows {
			column[k] = input.get_nth[vcomplex.Complex](k * columns + j)
		}
		column_norm := complex_column_norm(column)
		if column_norm == 0.0 {
			return error('qr_complex: columns are linearly dependent')
		}
		for i in 0 .. j {
			mut projection := vcomplex.Complex{}
			for k in 0 .. rows {
				projection = projection + q_data[k * columns + i].conjugate() * column[k]
			}
			r_data[i * columns + j] = projection
			for k in 0 .. rows {
				column[k] = column[k] - q_data[k * columns + i] * projection
			}
			// Reorthogonalize: the first projection can itself lose low-order
			// bits to cancellation, leaving a residual aligned with q_i that
			// the fixed cutoff below mistakes for an independent direction.
			// A second pass removes it and folds the correction into R.
			mut correction := vcomplex.Complex{}
			for k in 0 .. rows {
				correction = correction + q_data[k * columns + i].conjugate() * column[k]
			}
			r_data[i * columns + j] = r_data[i * columns + j] + correction
			for k in 0 .. rows {
				column[k] = column[k] - q_data[k * columns + i] * correction
			}
		}

		residual_norm := complex_column_norm(column)
		if residual_norm <= 1e-12 * column_norm {
			return error('qr_complex: columns are linearly dependent')
		}
		diagonal := vcomplex.complex(residual_norm, 0.0)
		r_data[j * columns + j] = diagonal
		for k in 0 .. rows {
			q_data[k * columns + j] = vcomplex.complex(column[k].re / residual_norm, column[k].im / residual_norm)
		}
	}

	q := vtl.from_array(q_data, [rows, columns])!
	r := vtl.from_array(r_data, [columns, columns])!
	return q, r
}

// complex_column_norm computes the Euclidean norm of a complex vector using
// scaled accumulation: each component is divided by the largest real/imaginary
// magnitude before squaring. This avoids overflow for large finite magnitudes
// (where squaring directly would produce infinity) and underflow for tiny ones.
fn complex_column_norm(values []vcomplex.Complex) f64 {
	mut scale := 0.0
	for value in values {
		re := math.abs(value.re)
		im := math.abs(value.im)
		if re > scale {
			scale = re
		}
		if im > scale {
			scale = im
		}
	}
	if scale == 0.0 {
		return 0.0
	}
	mut sum := 0.0
	for value in values {
		re := value.re / scale
		im := value.im / scale
		sum += re * re + im * im
	}
	return scale * math.sqrt(sum)
}
