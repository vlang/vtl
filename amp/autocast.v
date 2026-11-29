module amp

// ComputeDtype is the dtype an autocast policy may select. VTL tensors have
// no f16 element type, so half-precision autocast is explicitly unsupported.
pub enum ComputeDtype {
	f32
	f64
}

// AutocastPolicy records the desired compute dtype for eligible operations.
// It is a policy object only: callers apply the dtype through backend-specific
// kernels, so no tensor is silently converted.
pub struct AutocastPolicy {
pub:
	enabled bool
	dtype   ComputeDtype
}

// new_policy creates a policy. Disabled policies keep the caller's dtype.
pub fn new_policy(enabled bool, dtype ComputeDtype) !&AutocastPolicy {
	return &AutocastPolicy{ enabled: enabled, dtype: dtype }
}

// eligible_ops lists operations with an autocast rule.
pub fn eligible_ops() []string {
	return ['matmul', 'conv2d', 'elementwise', 'reduction']
}

// dtype_for returns the compute dtype for an operation. Unknown operations
// fail explicitly rather than inheriting a cast implicitly.
pub fn (p &AutocastPolicy) dtype_for(operation string) !ComputeDtype {
	if !p.enabled {
		return error('autocast: policy is disabled; no dtype is selected')
	}
	if operation !in eligible_ops() {
		return error('autocast: operation ${operation} has no dtype rule')
	}
	return p.dtype
}

// requires_half_support reports whether a requested dtype would need an f16
// tensor representation. It is always false for the supported enum, but the
// helper makes the boundary explicit for callers reading dtype names.
pub fn requires_half_support(name string) !bool {
	if name == 'f16' || name == 'bfloat16' {
		return error('autocast: ${name} tensors are not supported by VTL')
	}
	if name in ['f32', 'f64'] {
		return false
	}
	return error('autocast: unknown dtype ${name}')
}
