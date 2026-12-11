import math
import math.complex as cmplx
import vtl
import vtl.la

fn main() {
	// The zero leading diagonal forces a row swap during partial pivoting.
	a := vtl.from_array[cmplx.Complex]([
		cmplx.Complex{},
		cmplx.Complex{ re: 1, im: 1 },
		cmplx.Complex{ re: 2 },
		cmplx.Complex{ re: 3, im: -1 },
	], [2, 2]) or { panic(err) }
	b := vtl.from_1d[cmplx.Complex]([
		cmplx.Complex{ re: 1, im: 3 },
		cmplx.Complex{ re: 9, im: -1 },
	]) or { panic(err) }

	x := la.solve_complex(a, b) or { panic(err) }

	assert math.abs(x.get_nth(0).re - 1) < 1e-12
	assert math.abs(x.get_nth(0).im + 1) < 1e-12
	assert math.abs(x.get_nth(1).re - 2) < 1e-12
	assert math.abs(x.get_nth(1).im - 1) < 1e-12
	inverse := la.inv_complex(a) or { panic(err) }
	identity := la.matmul(a, inverse) or { panic(err) }
	determinant := la.det_complex(a) or { panic(err) }
	assert math.abs(determinant.get_nth(0).re + 2) < 1e-12
	assert math.abs(determinant.get_nth(0).im + 2) < 1e-12
	assert math.abs(identity.get([0, 0]).re - 1) < 1e-12
	assert math.abs(identity.get([0, 1]).re) < 1e-12
	assert math.abs(identity.get([1, 0]).re) < 1e-12
	assert math.abs(identity.get([1, 1]).re - 1) < 1e-12
	println('Solution: ${x.to_array()}')
	println('Inverse: ${inverse.to_array()}')
	println('Determinant: ${determinant.get_nth(0)}')

	// Hermitian positive-definite matrix: Cholesky returns L with A = L * L^H.
	hermitian := vtl.from_array[cmplx.Complex]([
		cmplx.Complex{ re: 4 },
		cmplx.Complex{ re: 1, im: 1 },
		cmplx.Complex{ re: 1, im: -1 },
		cmplx.Complex{ re: 3 },
	], [2, 2]) or { panic(err) }
	lower := la.cholesky_complex(hermitian) or { panic(err) }
	assert math.abs(lower.get([0, 0]).re - 2) < 1e-12
	assert math.abs(lower.get([1, 0]).re - 0.5) < 1e-12
	assert math.abs(lower.get([1, 0]).im + 0.5) < 1e-12
	assert math.abs(lower.get([1, 1]).re - math.sqrt(2.5)) < 1e-12

	factors_l, factors_u, pivots := la.lu_complex(a) or { panic(err) }
	assert factors_l.shape == [2, 2]
	assert factors_u.shape == [2, 2]
	assert pivots.size == 2
	println('Cholesky factor: ${lower.to_array()}')
	println('LU: L=${factors_l.to_array()}, U=${factors_u.to_array()}, pivots=${pivots.to_array()}')
}
