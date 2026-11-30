module vtl

import math

// FusedScalarOp is one scalar arithmetic operation in a fused chain. It lives
// in vtl so plans, autograd helpers, and nn layers share the same kernel
// instead of re-implementing scalar walks at each integration point.
pub enum FusedScalarOp {
	add_scalar
	multiply_scalar
}

// fused_scalar_chain applies scalar operations in order using one output
// buffer. The eager promoted helpers allocate a result (and a scalar tensor)
// for every operation; this kernel allocates once and mutates the buffer in
// place while keeping each operation and each scalar conversion, so the result
// is bit-for-bit the same as the equivalent eager chain.
pub fn fused_scalar_chain[T](input &Tensor[T], ops []FusedScalarOp, scalars []f64) !&Tensor[T] {
	if ops.len != scalars.len {
		return error('vtl: fused scalar chain requires one scalar per operation')
	}
	for scalar in scalars {
		if math.is_nan(scalar) || math.is_inf(scalar, 0) {
			return error('vtl: fused scalar chain requires finite scalars')
		}
	}
	mut out := from_array[T](input.to_array(), input.shape)!
	for i, op in ops {
		scalar := cast[T](scalars[i])
		match op {
			.add_scalar {
				for j in 0 .. out.size {
					out.data.data[j] = out.data.data[j] + scalar
				}
			}
			.multiply_scalar {
				for j in 0 .. out.size {
					out.data.data[j] = out.data.data[j] * scalar
				}
			}
		}
	}
	return out
}
