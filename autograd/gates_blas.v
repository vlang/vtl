module autograd

import vsl.blas
import vsl.la as vsl_la
import vtl

fn gate_matmul[T](a &vtl.Tensor[T], b &vtl.Tensor[T]) !&vtl.Tensor[T] {
	a.assert_matrix()!
	b.assert_matrix()!
	if a.shape[1] != b.shape[0] {
		return error('Invalid shapes for matrix multiplication ${a.shape} and ${b.shape}')
	}
	$if T is f32 {
		res := gate_matmul_f32(unsafe { &vtl.Tensor[f32](a) }, unsafe { &vtl.Tensor[f32](b) })!
		return unsafe { &vtl.Tensor[T](res) }
	}
	ma := gate_matmul_data[T](a)
	mb := gate_matmul_data[T](b)
	mut dm := vsl_la.Matrix.new[f64](a.shape[0], b.shape[1])
	mam := vsl_la.Matrix.raw(a.shape[0], a.shape[1], ma)
	mbm := vsl_la.Matrix.raw(b.shape[0], b.shape[1], mb)
	vsl_la.matrix_matrix_mul(mut dm, 1.0, mam, mbm)
	res := vtl.from_array[f64](dm.data, [a.shape[0], b.shape[1]])!
	if sizeof(T) == 4 {
		return unsafe { &vtl.Tensor[T](res.as_f32()) }
	}
	return unsafe { &vtl.Tensor[T](res) }
}

// gate_matmul_f32 performs f32 matrix multiplication directly through VSL's
// packed AVX2+FMA sgemm without f32 -> f64 -> f32 round-trips, borrowing
// row-major and transposed (col-major) contiguous operands in place.
fn gate_matmul_f32(a &vtl.Tensor[f32], b &vtl.Tensor[f32]) !&vtl.Tensor[f32] {
	m := a.shape[0]
	k := a.shape[1]
	n := b.shape[1]
	if m == 0 || n == 0 || k == 0 {
		return vtl.zeros[f32]([m, n])
	}
	a_data, trans_a, lda := gate_matmul_f32_operand(a, m)
	b_data, trans_b, ldb := gate_matmul_f32_operand(b, k)
	mut res := vtl.empty[f32]([m, n], memory: .row_major)
	blas.sgemm(trans_a, trans_b, m, n, k, f32(1.0), a_data, lda, b_data, ldb, f32(0.0), mut
		res.data.data, n)
	return res
}

fn gate_matmul_f32_operand(t &vtl.Tensor[f32], rows int) ([]f32, blas.Transpose, int) {
	if t.is_row_major_contiguous() && t.data.data.len == t.size {
		return t.data.data[..t.size], blas.Transpose.no_trans, t.shape[1]
	}
	if t.is_col_major_contiguous() && t.data.data.len == t.size {
		return t.data.data[..t.size], blas.Transpose.trans, rows
	}
	return t.to_array(), blas.Transpose.no_trans, t.shape[1]
}

// gate_matmul_data returns the logical values of a tensor as contiguous row-major f64 data.
// It borrows already contiguous f64 or converted f64 storage and only copies strided views.
fn gate_matmul_data[T](t &vtl.Tensor[T]) []f64 {
	converted := t.as_f64()
	if converted.is_row_major_contiguous() {
		return converted.data.data[..converted.size]
	}
	return converted.to_array()
}

// MatMulGate defines a public data structure for this module.
pub struct MatMulGate[T] {
pub:
	a &Variable[T] = unsafe { nil }
	b &Variable[T] = unsafe { nil }
}

// matmul_gate exposes this operation as part of the public API.
pub fn matmul_gate[T](a &Variable[T], b &Variable[T]) &MatMulGate[T] {
	return &MatMulGate[T]{
		a: a
		b: b
	}
}

// backward exposes this operation as part of the public API.
pub fn (g &MatMulGate[T]) backward(payload &Payload[T]) ![]&vtl.Tensor[T] {
	gradient := payload.variable.grad
	r0 := gate_matmul[T](gradient, g.b.value.t()!)!
	r1 := gate_matmul[T](g.a.value.t()!, gradient)!
	return [r0, r1]
}

fn mat_mul_gate_backward_dispatch[T](gate voidptr, payload voidptr) ![]voidptr {
	typed_payload := unsafe { &Payload[T](payload) }
	tensors := unsafe { (&MatMulGate[T](gate)).backward(typed_payload)! }
	return tensor_ptrs_to_voidptrs[T](tensors)
}

// cache exposes this operation as part of the public API.
pub fn (g &MatMulGate[T]) cache(mut result Variable[T], args ...CacheParam) ! {
	a := args[0]
	b := args[1]

	match a {
		Variable[T] {
			match b {
				Variable[T] {
					register[T]('MatMul', voidptr(g), mat_mul_gate_backward_dispatch[T], result, [
						a,
						b,
					])!
				}
				else {
					return error('MatMulGate: b must be a Variable')
				}
			}
		}
		else {
			return error('MatMulGate: a must be a Variable')
		}
	}
}
