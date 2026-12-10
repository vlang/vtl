module la

import math
import math.complex as vcomplex
import vtl

fn complex_close(a vcomplex.Complex, b vcomplex.Complex, tolerance f64) bool {
	return math.abs(a.re - b.re) <= tolerance && math.abs(a.im - b.im) <= tolerance
}

fn hermitian_test_matrix() !&vtl.Tensor[vcomplex.Complex] {
	return vtl.from_2d([
		[
			vcomplex.complex(4.0, 0.0),
			vcomplex.complex(1.0, 1.0),
		],
		[
			vcomplex.complex(1.0, -1.0),
			vcomplex.complex(3.0, 0.0),
		],
	])!
}

fn test_cholesky_complex_reconstructs_hermitian_matrix() ! {
	input := hermitian_test_matrix()!
	lower := cholesky_complex(input)!
	assert lower.shape == [2, 2]
	for row in 0 .. 2 {
		for column in 0 .. 2 {
			if column > row {
				assert complex_close(lower.get_nth[vcomplex.Complex](row * 2 + column),
					vcomplex.Complex{}, 1e-14)
			}
		}
		assert lower.get_nth[vcomplex.Complex](row * 2 + row).im == 0.0
		assert lower.get_nth[vcomplex.Complex](row * 2 + row).re > 0.0
	}

	for row in 0 .. 2 {
		for column in 0 .. 2 {
			mut product := vcomplex.Complex{}
			for k in 0 .. 2 {
				product += lower.get_nth[vcomplex.Complex](row * 2 + k) *
					lower.get_nth[vcomplex.Complex](column * 2 + k).conjugate()
			}
			assert complex_close(product, input.get_nth[vcomplex.Complex](row * 2 + column),
				1e-13), 'reconstruction failed at ${row},${column}: ${product}'
		}
	}
}

fn test_cholesky_complex_reconstructs_generated_positive_definite_matrix() ! {
	generator := [
		[
			vcomplex.complex(1.0, 2.0),
			vcomplex.complex(0.5, -1.0),
			vcomplex.complex(2.0, 0.5),
		],
		[
			vcomplex.complex(-1.0, 0.0),
			vcomplex.complex(3.0, 1.0),
			vcomplex.complex(0.0, -2.0),
		],
		[
			vcomplex.complex(0.25, 1.0),
			vcomplex.complex(1.0, 1.0),
			vcomplex.complex(2.0, -0.5),
		],
	]
	mut product := [][]vcomplex.Complex{len: 3, init: []vcomplex.Complex{len: 3}}
	for row in 0 .. 3 {
		for column in 0 .. 3 {
			mut sum := vcomplex.Complex{}
			for k in 0 .. 3 {
				sum += generator[row][k] * generator[column][k].conjugate()
			}
			if row == column {
				sum += vcomplex.complex(1.0, 0.0)
			}
			product[row][column] = sum
		}
	}
	input := vtl.from_2d(product)!
	lower := cholesky_complex(input)!
	for row in 0 .. 3 {
		for column in 0 .. 3 {
			mut reconstructed := vcomplex.Complex{}
			for k in 0 .. 3 {
				reconstructed += lower.get_nth[vcomplex.Complex](row * 3 + k) *
					lower.get_nth[vcomplex.Complex](column * 3 + k).conjugate()
			}
			assert complex_close(reconstructed, input.get_nth[vcomplex.Complex](row * 3 + column),
				1e-12), 'reconstruction failed at ${row},${column}: ${reconstructed}'
		}
	}
}

fn test_cholesky_complex_rejects_non_hermitian_matrix() ! {
	input := vtl.from_2d([
		[vcomplex.complex(1.0, 0.0), vcomplex.complex(0.0, 1.0)]
		[vcomplex.complex(0.0, 1.0), vcomplex.complex(1.0, 0.0)]
	])!
	cholesky_complex(input) or {
		assert err.msg().contains('Hermitian')
		return
	}
	assert false, 'non-Hermitian input should be rejected'
}

fn test_cholesky_complex_rejects_indefinite_matrix() ! {
	input := vtl.from_2d([
		[vcomplex.complex(1.0, 0.0), vcomplex.complex(2.0, 0.0)]
		[vcomplex.complex(2.0, 0.0), vcomplex.complex(1.0, 0.0)]
	])!
	cholesky_complex(input) or {
		assert err.msg().contains('positive definite')
		return
	}
	assert false, 'indefinite input should be rejected'
}

fn test_cholesky_complex_rejects_non_finite_matrix() ! {
	input := vtl.from_2d([
		[vcomplex.complex(math.nan(), 0.0), vcomplex.Complex{}]
		[vcomplex.Complex{}, vcomplex.complex(1.0, 0.0)]
	])!
	cholesky_complex(input) or {
		assert err.msg().contains('finite')
		return
	}
	assert false, 'non-finite input should be rejected'
}

fn lu_test_matrix() !&vtl.Tensor[vcomplex.Complex] {
	return vtl.from_2d([
		[
			vcomplex.complex(0.0, 2.0),
			vcomplex.complex(1.0, -1.0),
			vcomplex.complex(3.0, 0.5),
		],
		[
			vcomplex.complex(2.0, 0.0),
			vcomplex.complex(-1.0, 1.0),
			vcomplex.complex(0.0, 1.0),
		],
		[
			vcomplex.complex(1.0, -0.5),
			vcomplex.complex(2.0, 0.0),
			vcomplex.complex(1.0, 1.0),
		],
	])!
}

fn permuted_rows(input &vtl.Tensor[vcomplex.Complex], pivots &vtl.Tensor[int], columns int) [][]vcomplex.Complex {
	rows := input.shape[0]
	mut permuted := [][]vcomplex.Complex{len: rows, init: []vcomplex.Complex{len: columns}}
	for row in 0 .. rows {
		for column in 0 .. columns {
			permuted[row][column] = input.get_nth[vcomplex.Complex](row * columns + column)
		}
	}
	for k in 0 .. pivots.size {
		pivot := pivots.get_nth[int](k)
		if pivot != k {
			permuted[k], permuted[pivot] = permuted[pivot], permuted[k]
		}
	}
	return permuted
}

fn test_lu_complex_reconstructs_permuted_matrix() ! {
	input := lu_test_matrix()!
	lower, upper, pivots := lu_complex(input)!
	assert lower.shape == [3, 3]
	assert upper.shape == [3, 3]
	assert pivots.shape == [3]
	permuted := permuted_rows(input, pivots, 3)
	for row in 0 .. 3 {
		for column in 0 .. 3 {
			mut product := vcomplex.Complex{}
			for k in 0 .. 3 {
				product += lower.get_nth[vcomplex.Complex](row * 3 + k) *
					upper.get_nth[vcomplex.Complex](k * 3 + column)
			}
			assert complex_close(product, permuted[row][column], 1e-12), 'PA != LU at ${row},${column}: ${product}'
		}
	}
	for row in 0 .. 3 {
		assert complex_close(lower.get_nth[vcomplex.Complex](row * 3 + row),
			vcomplex.complex(1.0, 0.0), 1e-14)
	}
	for row in 0 .. 3 {
		for column in row + 1 .. 3 {
			assert complex_close(lower.get_nth[vcomplex.Complex](row * 3 + column),
				vcomplex.Complex{}, 0.0)
			assert complex_close(upper.get_nth[vcomplex.Complex](column * 3 + row),
				vcomplex.Complex{}, 0.0)
		}
	}
}

fn test_lu_complex_reconstructs_rectangular_matrices() ! {
	tall := vtl.from_2d([
		[vcomplex.complex(1.0, 1.0), vcomplex.complex(2.0, 0.0)]
		[vcomplex.complex(0.0, -1.0), vcomplex.complex(3.0, 2.0)]
		[vcomplex.complex(4.0, 0.5), vcomplex.complex(1.0, -1.0)]
	])!
	lower, upper, pivots := lu_complex(tall)!
	assert lower.shape == [3, 2]
	assert upper.shape == [2, 2]
	permuted := permuted_rows(tall, pivots, 2)
	for row in 0 .. 3 {
		for column in 0 .. 2 {
			mut product := vcomplex.Complex{}
			for k in 0 .. 2 {
				product += lower.get_nth[vcomplex.Complex](row * 2 + k) *
					upper.get_nth[vcomplex.Complex](k * 2 + column)
			}
			assert complex_close(product, permuted[row][column], 1e-12)
		}
	}

	wide := vtl.from_2d([
		[vcomplex.complex(1.0, 0.0), vcomplex.complex(2.0, 1.0), vcomplex.complex(3.0, 0.0)]
		[vcomplex.complex(0.0, 1.0), vcomplex.complex(1.0, 0.0), vcomplex.complex(2.0, -1.0)]
	])!
	wide_lower, wide_upper, wide_pivots := lu_complex(wide)!
	assert wide_lower.shape == [2, 2]
	assert wide_upper.shape == [2, 3]
	wide_permuted := permuted_rows(wide, wide_pivots, 3)
	for row in 0 .. 2 {
		for column in 0 .. 3 {
			mut product := vcomplex.Complex{}
			for k in 0 .. 2 {
				product += wide_lower.get_nth[vcomplex.Complex](row * 2 + k) *
					wide_upper.get_nth[vcomplex.Complex](k * 3 + column)
			}
			assert complex_close(product, wide_permuted[row][column], 1e-12)
		}
	}
}

fn test_lu_complex_handles_singular_matrix() ! {
	input := vtl.from_2d([
		[vcomplex.complex(1.0, 0.0), vcomplex.complex(2.0, 0.0)]
		[vcomplex.complex(2.0, 0.0), vcomplex.complex(4.0, 0.0)]
	])!
	lower, upper, pivots := lu_complex(input)!
	permuted := permuted_rows(input, pivots, 2)
	for row in 0 .. 2 {
		for column in 0 .. 2 {
			mut product := vcomplex.Complex{}
			for k in 0 .. 2 {
				product += lower.get_nth[vcomplex.Complex](row * 2 + k) *
					upper.get_nth[vcomplex.Complex](k * 2 + column)
			}
			assert complex_close(product, permuted[row][column], 1e-12)
		}
	}
}

fn test_lu_complex_rejects_non_finite_matrix() ! {
	input := vtl.from_2d([
		[vcomplex.complex(1.0, math.inf(1)), vcomplex.Complex{}]
		[vcomplex.Complex{}, vcomplex.complex(1.0, 0.0)]
	])!
	lu_complex(input) or {
		assert err.msg().contains('finite')
		return
	}
	assert false, 'non-finite input should be rejected'
}
