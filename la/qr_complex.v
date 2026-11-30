module la

import math
import math.complex as vcomplex
import vtl

// qr_complex computes the reduced QR factorization of a complex matrix.
// `q` has shape [m, n] with orthonormal columns and `r` is upper triangular
// with shape [n, n], so `input` is reconstructed as q * r.
//
// The implementation uses modified Gram-Schmidt with complex inner products
// (conjugate transpose of the left operand), with a second full reorthogonality
// sweep. Linearly dependent columns and non-finite inputs are rejected rather
// than producing a rank-deficient or NaN-contaminated factor.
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
			value := input.get([k, j])
			if math.is_nan(value.re) || math.is_inf(value.re, 0)
				|| math.is_nan(value.im) || math.is_inf(value.im, 0) {
				return error('qr_complex: input values must be finite')
			}
			column[k] = value
		}
		column_scale := complex_column_norm(column)
		if column_scale.unit_norm == 0.0 {
			return error('qr_complex: columns are linearly dependent')
		}
		// Project in units of the column's largest component: at subnormal
		// scale the correction would round away, and scale * unit_norm would
		// overflow for large finite columns. R is rescaled to the original
		// units after each projection.
		mut scaled := []vcomplex.Complex{len: rows}
		for k in 0 .. rows {
			scaled[k] = vcomplex.complex(column[k].re / column_scale.scale,
				column[k].im / column_scale.scale)
		}
		for i in 0 .. j {
			mut projection := vcomplex.Complex{}
			for k in 0 .. rows {
				projection = projection + q_data[k * columns + i].conjugate() * scaled[k]
			}
			r_data[i * columns + j] = vcomplex.complex(projection.re * column_scale.scale,
				projection.im * column_scale.scale)
			for k in 0 .. rows {
				scaled[k] = scaled[k] - q_data[k * columns + i] * projection
			}
		}
		// Reorthogonalize only after the first sweep is complete: projecting
		// onto a later q_i can reintroduce an earlier component, so a per-column
		// second pass would leave the residual non-orthogonal to earlier columns.
		for i in 0 .. j {
			mut correction := vcomplex.Complex{}
			for k in 0 .. rows {
				correction = correction + q_data[k * columns + i].conjugate() * scaled[k]
			}
			current := r_data[i * columns + j]
			r_data[i * columns + j] = vcomplex.complex(current.re + correction.re * column_scale.scale,
				current.im + correction.im * column_scale.scale)
			for k in 0 .. rows {
				scaled[k] = scaled[k] - q_data[k * columns + i] * correction
			}
		}

		residual_scale := complex_column_norm(scaled)
		// Both factors are dimensionless and bounded, so this ratio cannot
		// overflow even when the original column norm is not representable.
		relative := (residual_scale.scale / column_scale.unit_norm) * residual_scale.unit_norm
		if relative <= 1e-12 {
			return error('qr_complex: columns are linearly dependent')
		}
		residual_norm := column_scale.scale * residual_scale.scale * residual_scale.unit_norm
		if math.is_nan(residual_norm) || math.is_inf(residual_norm, 0) {
			return error('qr_complex: input values must be finite')
		}
		r_data[j * columns + j] = vcomplex.complex(residual_norm, 0.0)
		for k in 0 .. rows {
			// Normalize from the scaled components: for subnormal columns
			// scale * unit_norm rounds back to scale, so dividing by it would
			// leave Q with a squared norm above one.
			q_data[k * columns + j] = vcomplex.complex((scaled[k].re / residual_scale.scale) / residual_scale.unit_norm,
				(scaled[k].im / residual_scale.scale) / residual_scale.unit_norm)
		}
	}

	q := vtl.from_array(q_data, [rows, columns])!
	r := vtl.from_array(r_data, [columns, columns])!
	return q, r
}

// ColumnScale holds the largest component magnitude of a complex vector and
// the norm of the vector after dividing by that magnitude. Keeping the
// dimensionless norm separate lets callers normalize Q even when the rescaled
// norm rounds back to the scale for subnormal inputs.
struct ColumnScale {
	scale     f64
	unit_norm f64
}

// complex_column_norm computes the Euclidean norm of a complex vector using
// scaled accumulation: each component is divided by the largest real/imaginary
// magnitude before squaring. This avoids overflow for large finite magnitudes
// (where squaring directly would produce infinity) and underflow for tiny ones.
fn complex_column_norm(values []vcomplex.Complex) ColumnScale {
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
		return ColumnScale{}
	}
	mut sum := 0.0
	for value in values {
		re := value.re / scale
		im := value.im / scale
		sum += re * re + im * im
	}
	return ColumnScale{ scale: scale, unit_norm: math.sqrt(sum) }
}
