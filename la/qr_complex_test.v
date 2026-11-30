module la

import math
import math.complex as vcomplex
import vtl

fn qr_test_matrix() !&vtl.Tensor[vcomplex.Complex] {
	return vtl.from_array([
		vcomplex.complex(1, 0),
		vcomplex.complex(2, 1)
		vcomplex.complex(3, -1),
		vcomplex.complex(4, 2)
		vcomplex.complex(-2, 0.5),
		vcomplex.complex(1, -3),
	], [3, 2])!
}

fn qr_close(a vcomplex.Complex, b vcomplex.Complex, tolerance f64) bool {
	return math.abs(a.re - b.re) < tolerance && math.abs(a.im - b.im) < tolerance
}

fn test_qr_complex_is_unitary_and_reconstructs_input() ! {
	input := qr_test_matrix()!
	q, r := qr_complex(input)!
	assert q.shape == [3, 2]
	assert r.shape == [2, 2]

	for i in 0 .. 2 {
		for j in 0 .. 2 {
			mut inner := vcomplex.Complex{}
			for k in 0 .. 3 {
				inner = inner + q.get_nth[vcomplex.Complex](k * 2 + i).conjugate() *
					q.get_nth[vcomplex.Complex](k * 2 + j)
			}
			expected := if i == j { vcomplex.complex(1, 0) } else { vcomplex.Complex{} }
			assert qr_close(inner, expected, 1e-10), 'Q is not unitary at ${i},${j}: ${inner}'
		}
	}

	for i in 0 .. 2 {
		for j in 0 .. i {
			assert qr_close(r.get_nth[vcomplex.Complex](i * 2 + j), vcomplex.Complex{}, 1e-12)
		}
	}

	for k in 0 .. 3 {
		for j in 0 .. 2 {
			mut product := vcomplex.Complex{}
			for i in 0 .. 2 {
				product = product + q.get_nth[vcomplex.Complex](k * 2 + i) *
					r.get_nth[vcomplex.Complex](i * 2 + j)
			}
			assert qr_close(product, input.get_nth[vcomplex.Complex](k * 2 + j), 1e-10), 'QR does not reconstruct input at ${k},${j}: ${product}'
		}
	}
}

fn test_qr_complex_rejects_bad_shapes() ! {
	qr_complex(vtl.from_array([vcomplex.complex(1, 0)], [1])!) or {
		assert err.msg().contains('2-D')
		return
	}
	assert false, 'non-2D input should be rejected'
}

fn test_qr_complex_rejects_wide_matrix() ! {
	input := vtl.from_array([
		vcomplex.complex(1, 0),
		vcomplex.complex(0, 1),
		vcomplex.complex(1, 1),
	], [1, 3])!
	qr_complex(input) or {
		assert err.msg().contains('rows >= columns')
		return
	}
	assert false, 'wide matrix should be rejected'
}

fn test_qr_complex_rejects_empty_matrix() ! {
	input := vtl.from_array([]vcomplex.Complex{}, [0, 2])!
	qr_complex(input) or {
		assert err.msg().contains('empty')
		return
	}
	assert false, 'empty matrix should be rejected'
}

fn test_qr_complex_rejects_dependent_columns() ! {
	input := vtl.from_array([
		vcomplex.complex(1, 0),
		vcomplex.complex(2, 0)
		vcomplex.complex(3, 0),
		vcomplex.complex(6, 0),
	], [2, 2])!
	qr_complex(input) or {
		assert err.msg().contains('linearly dependent')
		return
	}
	assert false, 'dependent columns should be rejected'
}

fn qr_close_relative(a vcomplex.Complex, b vcomplex.Complex, rel_tolerance f64) bool {
	mut scale := math.abs(b.re)
	if math.abs(b.im) > scale {
		scale = math.abs(b.im)
	}
	if scale == 0.0 {
		return qr_close(a, b, rel_tolerance)
	}
	tolerance := rel_tolerance * scale
	return math.abs(a.re - b.re) < tolerance && math.abs(a.im - b.im) < tolerance
}

fn test_qr_complex_handles_large_finite_scalar() ! {
	input := vtl.from_array([vcomplex.complex(1e200, 0)], [1, 1])!
	q, r := qr_complex(input)!
	assert q.shape == [1, 1]
	assert r.shape == [1, 1]

	q0 := q.get_nth[vcomplex.Complex](0)
	r0 := r.get_nth[vcomplex.Complex](0)
	assert qr_close(q0, vcomplex.complex(1, 0), 1e-12), 'Q not finite/normalized: ${q0}'
	assert qr_close_relative(r0, vcomplex.complex(1e200, 0), 1e-12), 'R not finite: ${r0}'

	product := q0 * r0
	assert qr_close_relative(product, vcomplex.complex(1e200, 0), 1e-12), 'QR reconstruction invalid: ${product}'
}

fn test_qr_complex_handles_tiny_finite_scalar() ! {
	input := vtl.from_array([vcomplex.complex(1e-13, 0)], [1, 1])!
	q, r := qr_complex(input) or {
		assert false, 'tiny finite scalar must not be rejected as dependent: ${err.msg()}'
		return
	}
	assert q.shape == [1, 1]
	assert r.shape == [1, 1]

	q0 := q.get_nth[vcomplex.Complex](0)
	r0 := r.get_nth[vcomplex.Complex](0)
	assert qr_close(q0, vcomplex.complex(1, 0), 1e-12), 'Q not normalized: ${q0}'
	assert math.abs(r0.re - 1e-13) < 1e-15, 'R not expected tiny magnitude: ${r0}'

	product := q0 * r0
	assert math.abs(product.re - 1e-13) < 1e-15, 'QR reconstruction invalid: ${product}'
}

fn test_qr_complex_rejects_equal_large_columns() ! {
	input := vtl.from_array([
		vcomplex.complex(1e10, 0),
		vcomplex.complex(1e10, 0)
		vcomplex.complex(1e10, 0),
		vcomplex.complex(1e10, 0),
	], [2, 2])!
	qr_complex(input) or {
		assert err.msg().contains('linearly dependent')
		return
	}
	assert false, 'equal large columns should be rejected as dependent'
}

fn test_qr_complex_reorthogonalizes_across_all_earlier_columns() ! {
	input := vtl.from_array([
		vcomplex.complex(1, 0),
		vcomplex.complex(2, 0),
		vcomplex.complex(3, 0),
		vcomplex.complex(2, 0),
		vcomplex.complex(5, 0),
		vcomplex.complex(7, 0),
		vcomplex.complex(3, 0),
		vcomplex.complex(7, 0),
		vcomplex.complex(10 + 1e-10, 0),
	], [3, 3])!

	q, _ := qr_complex(input)!
	for i in 0 .. 3 {
		for j in 0 .. 3 {
			mut inner := vcomplex.Complex{}
			for k in 0 .. 3 {
				inner = inner + q.get_nth[vcomplex.Complex](k * 3 + i).conjugate() *
					q.get_nth[vcomplex.Complex](k * 3 + j)
			}
			expected := if i == j { vcomplex.complex(1, 0) } else { vcomplex.Complex{} }
			assert qr_close(inner, expected, 1e-10), 'Q not orthonormal at ${i},${j}: ${inner}'
		}
	}
}

fn test_qr_complex_normalizes_subnormal_complex_scalar() ! {
	t := math.smallest_non_zero_f64
	input := vtl.from_array([vcomplex.complex(t, t)], [1, 1])!
	q, r := qr_complex(input)!
	q0 := q.get_nth[vcomplex.Complex](0)
	r0 := r.get_nth[vcomplex.Complex](0)
	squared_norm := q0.re * q0.re + q0.im * q0.im
	assert math.abs(squared_norm - 1.0) < 1e-12, 'Q column not normalized: ${squared_norm}'
	assert !math.is_nan(r0.re) && !math.is_inf(r0.re, 0), 'R is not finite: ${r0}'
}

fn test_qr_complex_rejects_non_finite_inputs() ! {
	for value in [vcomplex.complex(math.inf(1), 0), vcomplex.complex(math.nan(), 0)] {
		input := vtl.from_array([value], [1, 1])!
		qr_complex(input) or {
			assert err.msg().contains('finite'), 'unexpected error: ${err.msg()}'
			continue
		}
		assert false, 'non-finite input should be rejected'
	}
}

// The third column is 2^26 times the difference of the first two, so the
// matrix has rank two. A single projection leaves a cancellation residual far
// above the dependency cutoff; the second sweep must expose the dependence.
fn test_qr_complex_rejects_cancellation_dependent_columns() ! {
	step := 1.0 / 67108864.0 // 2^-26
	input := vtl.from_array([
		vcomplex.complex(1, 0),
		vcomplex.complex(1, 0),
		vcomplex.complex(0, 0),
		vcomplex.complex(1, 0),
		vcomplex.complex(1 + step, 0),
		vcomplex.complex(1, 0),
		vcomplex.complex(0, 0),
		vcomplex.complex(0, 0),
		vcomplex.complex(0, 0),
	], [3, 3])!

	qr_complex(input) or {
		assert err.msg().contains('linearly dependent'), 'unexpected error: ${err.msg()}'
		return
	}
	assert false, 'rank-two cancellation matrix should be rejected'
}

// Forming ||column|| as scale * unit_norm overflows for this finite matrix,
// even though Q = I and R = input are perfectly representable.
fn test_qr_complex_factors_large_finite_triangular_matrix() ! {
	large := 1.1e308
	input := vtl.from_array([
		vcomplex.complex(1, 0),
		vcomplex.complex(0, 0),
		vcomplex.complex(large, 0),
		vcomplex.complex(0, 0),
		vcomplex.complex(1, 0),
		vcomplex.complex(large, 0),
		vcomplex.complex(0, 0),
		vcomplex.complex(0, 0),
		vcomplex.complex(large, 0),
	], [3, 3])!
	q, r := qr_complex(input)!
	for i in 0 .. 3 {
		for j in 0 .. 3 {
			expected_q := if i == j { vcomplex.complex(1, 0) } else { vcomplex.Complex{} }
			assert qr_close(q.get_nth[vcomplex.Complex](i * 3 + j), expected_q, 1e-12), 'Q not identity at ${i},${j}'
			assert qr_close_relative(r.get_nth[vcomplex.Complex](i * 3 + j), input.get_nth[vcomplex.Complex](i * 3 + j),
				1e-12), 'R differs from input at ${i},${j}'
		}
	}
}

// Projections on subnormal columns round the correction away, so two identical
// subnormal columns can otherwise pass the dependence check.
fn test_qr_complex_rejects_identical_subnormal_columns() ! {
	t := math.smallest_non_zero_f64
	input := vtl.from_array([
		vcomplex.complex(t, 0),
		vcomplex.complex(t, 0),
		vcomplex.complex(t, 0),
		vcomplex.complex(t, 0),
		vcomplex.complex(t, 0),
		vcomplex.complex(t, 0),
	], [3, 2])!
	qr_complex(input) or {
		assert err.msg().contains('linearly dependent'), 'unexpected error: ${err.msg()}'
		return
	}
	assert false, 'identical subnormal columns should be rejected'
}
