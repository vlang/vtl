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
		for i in 0 .. j {
			mut projection := vcomplex.Complex{}
			for k in 0 .. rows {
				projection = projection + q_data[k * columns + i].conjugate() * column[k]
			}
			r_data[i * columns + j] = projection
			for k in 0 .. rows {
				column[k] = column[k] - q_data[k * columns + i] * projection
			}
		}

		mut norm_squared := 0.0
		for value in column {
			norm_squared += value.abs() * value.abs()
		}
		if norm_squared <= 1e-24 {
			return error('qr_complex: columns are linearly dependent')
		}
		diagonal := vcomplex.complex(math.sqrt(norm_squared), 0.0)
		r_data[j * columns + j] = diagonal
		for k in 0 .. rows {
			q_data[k * columns + j] = column[k] / diagonal
		}
	}

	q := vtl.from_array(q_data, [rows, columns])!
	r := vtl.from_array(r_data, [columns, columns])!
	return q, r
}
