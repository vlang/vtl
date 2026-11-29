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
