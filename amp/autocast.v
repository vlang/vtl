module amp

import vtl
import vtl.autograd
import vtl.la

// supported_compute_dtypes lists the real VTL dtypes an autocast policy may
// select. VTL has no f16 element type, so half precision is deliberately absent.
pub fn supported_compute_dtypes() []vtl.DType {
	return [vtl.DType.float32, vtl.DType.float64]
}

// eligible_ops lists operations with an autocast rule.
pub fn eligible_ops() []string {
	return ['matmul', 'conv2d', 'elementwise', 'reduction']
}

// AutocastPolicy records the compute dtype for eligible operations. It holds a
// real vtl.DType and provides typed helpers that cast actual tensors and
// autograd variables, so callers run eligible ops at the selected dtype.
pub struct AutocastPolicy {
pub:
	enabled bool
	dtype   vtl.DType
}

// new_policy validates the requested dtype and creates a policy. Disabled
// policies keep the caller's dtype, but the dtype must still be a supported
// compute dtype so an unsupported value cannot hide in a disabled policy.
pub fn new_policy(enabled bool, dtype vtl.DType) !&AutocastPolicy {
	if dtype !in supported_compute_dtypes() {
		return error('autocast: dtype ${dtype} is not a supported compute dtype')
	}
	return &AutocastPolicy{ enabled: enabled, dtype: dtype }
}

// dtype_for returns the compute dtype for an operation. Unknown operations
// fail explicitly rather than inheriting a cast implicitly.
pub fn (p &AutocastPolicy) dtype_for(operation string) !vtl.DType {
	if !p.enabled {
		return error('autocast: policy is disabled; no dtype is selected')
	}
	if operation !in eligible_ops() {
		return error('autocast: operation ${operation} has no dtype rule')
	}
	return p.dtype
}

// compute_dtype_for returns the dtype an eligible operation would run at for a
// real input tensor, combining the input dtype with the policy dtype through
// VTL's own promotion rules so no precision is silently lost.
pub fn (p &AutocastPolicy) compute_dtype_for[T](t &vtl.Tensor[T]) !vtl.DType {
	compute := p.dtype_for('elementwise')!
	input_dtype := vtl.dtype_of[T]()
	if input_dtype !in supported_compute_dtypes() {
		return error('autocast: dtype ${input_dtype} has no autocast rule')
	}
	return vtl.promote_types(input_dtype, compute)
}

// should_cast reports whether a real tensor would be converted under the
// policy. Non-floating dtypes are left alone.
pub fn (p &AutocastPolicy) should_cast[T](t &vtl.Tensor[T]) bool {
	if !p.enabled {
		return false
	}
	input_dtype := vtl.dtype_of[T]()
	return input_dtype in supported_compute_dtypes() && input_dtype != p.dtype
}

// cast_f32 casts a real tensor to f32 when the policy selects f32 autocast.
pub fn (p &AutocastPolicy) cast_f32[T](t &vtl.Tensor[T]) !&vtl.Tensor[f32] {
	if p.dtype_for('elementwise')! != .float32 {
		return error('autocast: policy compute dtype is not float32')
	}
	if vtl.dtype_of[T]() !in supported_compute_dtypes() {
		return error('autocast: cannot autocast dtype ${vtl.dtype_of[T]()}')
	}
	return t.as_f32()
}

// cast_f64 casts a real tensor to f64 when the policy selects f64 autocast.
pub fn (p &AutocastPolicy) cast_f64[T](t &vtl.Tensor[T]) !&vtl.Tensor[f64] {
	if p.dtype_for('elementwise')! != .float64 {
		return error('autocast: policy compute dtype is not float64')
	}
	if vtl.dtype_of[T]() !in supported_compute_dtypes() {
		return error('autocast: cannot autocast dtype ${vtl.dtype_of[T]()}')
	}
	return t.as_f64()
}

// cast_variable_f32 casts a real autograd variable to an f32 leaf variable,
// preserving requires_grad so downstream nn/la ops run at the compute dtype.
pub fn (p &AutocastPolicy) cast_variable_f32[T](v &autograd.Variable[T]) !&autograd.Variable[f32] {
	casted := p.cast_f32(v.value)!
	return autograd.ctx[f32]().variable(casted, requires_grad: v.requires_grad)
}

// cast_variable_f64 casts a real autograd variable to an f64 leaf variable.
pub fn (p &AutocastPolicy) cast_variable_f64[T](v &autograd.Variable[T]) !&autograd.Variable[f64] {
	casted := p.cast_f64(v.value)!
	return autograd.ctx[f64]().variable(casted, requires_grad: v.requires_grad)
}

// matmul_f32 runs a real la.matmul after casting both operands to the policy's
// f32 compute dtype, so an nn/la call site is actually governed by autocast.
pub fn (p &AutocastPolicy) matmul_f32[T, U](a &vtl.Tensor[T], b &vtl.Tensor[U]) !&vtl.Tensor[f32] {
	if p.dtype_for('matmul')! != .float32 {
		return error('autocast: policy compute dtype is not float32')
	}
	return la.matmul[f32](p.cast_f32(a)!, p.cast_f32(b)!)
}

// matmul_f64 runs a real la.matmul at the policy's f64 compute dtype.
pub fn (p &AutocastPolicy) matmul_f64[T, U](a &vtl.Tensor[T], b &vtl.Tensor[U]) !&vtl.Tensor[f64] {
	if p.dtype_for('matmul')! != .float64 {
		return error('autocast: policy compute dtype is not float64')
	}
	return la.matmul[f64](p.cast_f64(a)!, p.cast_f64(b)!)
}
