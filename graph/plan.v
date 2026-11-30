module graph

import math
import vtl
import vtl.autograd

// StepKind identifies a replayable elementwise operation. This initial slice
// covers scalar arithmetic chains, which can be fused into one replay step
// without dropping the original per-step scalars or their evaluation order.
pub enum StepKind {
	add_scalar
	multiply_scalar
}

// Step records one operation in a plan. value is the f64 fold of the scalars,
// exposed for inspection; values holds the original scalars in replay order so
// each cast and rounding step is preserved.
pub struct Step {
pub:
	kind   StepKind
	value  f64
	values []f64
}

// Plan is an explicit, replayable execution graph over a fixed input shape.
// It is pure-tensor only: autograd variables must stay on the eager path until
// gradient-aware capture is implemented.
pub struct Plan[T] {
mut:
	steps []Step
pub:
	input_shape []int
}

// new_plan creates an empty plan for a fixed input shape.
pub fn new_plan[T](input_shape []int) !&Plan[T] {
	if input_shape.len == 0 {
		return error('graph: input shape must have at least one dimension')
	}
	for dim in input_shape {
		if dim < 0 {
			return error('graph: input shape dimensions must be non-negative')
		}
	}
	return &Plan[T]{ input_shape: input_shape.clone() }
}

// add_scalar appends scalar addition.
pub fn (mut p Plan[T]) add_scalar(value f64) ! {
	if !is_finite_value(value) {
		return error('graph: scalar must be finite')
	}
	p.steps << Step{ kind: .add_scalar, value: value, values: [value] }
}

// multiply_scalar appends scalar multiplication.
pub fn (mut p Plan[T]) multiply_scalar(value f64) ! {
	if !is_finite_value(value) {
		return error('graph: scalar must be finite')
	}
	p.steps << Step{ kind: .multiply_scalar, value: value, values: [value] }
}

fn is_finite_value(value f64) bool {
	return !math.is_nan(value) && !math.is_inf(value, 0)
}

// step_count reports the number of replayable steps.
pub fn (p &Plan[T]) step_count() int {
	return p.steps.len
}

// steps_copy returns a copy of the recorded steps for inspection.
pub fn (p &Plan[T]) steps_copy() []Step {
	return p.steps.clone()
}

// optimize groups adjacent steps of the same kind into a single replay step.
// Addition chains combine by addition and multiplication chains by
// multiplication for the inspected value, while the original scalars stay in
// order for replay. It returns the number of removed steps.
pub fn (mut p Plan[T]) optimize() int {
	mut fused := []Step{}
	mut group_kind := StepKind.add_scalar
	mut group_value := 0.0
	mut group_values := []f64{}
	mut has_group := false
	for step in p.steps {
		if has_group && group_kind == step.kind {
			group_value = if group_kind == .add_scalar {
				group_value + step.value
			} else {
				group_value * step.value
			}
		} else {
			// Emit the completed group; each group allocates its scalar buffer
			// only once instead of cloning the accumulated prefix per merge.
			if has_group {
				fused << Step{ kind: group_kind, value: group_value, values: group_values }
			}
			has_group = true
			group_kind = step.kind
			group_value = step.value
			group_values = []f64{}
		}
		for scalar in step.values {
			group_values << scalar
		}
	}
	if has_group {
		fused << Step{ kind: group_kind, value: group_value, values: group_values }
	}
	removed := p.steps.len - fused.len
	p.steps = fused
	return removed
}

// run validates the input shape and replays the plan through the fused vtl
// kernel: one output tensor is allocated and updated in place instead of one
// tensor per scalar. Results match the equivalent eager scalar operations in
// the same order, including per-step scalar conversion and floating-point
// rounding.
pub fn (p &Plan[T]) run(input &vtl.Tensor[T]) !&vtl.Tensor[T] {
	if input.shape != p.input_shape {
		return error('graph: input shape ${input.shape} does not match plan shape ${p.input_shape}')
	}
	mut ops := []vtl.FusedScalarOp{cap: p.steps.len}
	mut scalars := []f64{cap: p.steps.len}
	for step in p.steps {
		op := match step.kind {
			.add_scalar { vtl.FusedScalarOp.add_scalar }
			.multiply_scalar { vtl.FusedScalarOp.multiply_scalar }
		}
		values := if step.values.len > 0 { step.values } else { [step.value] }
		for scalar in values {
			ops << op
			scalars << scalar
		}
	}
	if ops.len == 0 {
		return input
	}
	return vtl.fused_scalar_chain[T](input, ops, scalars)
}

// forward_variable replays a plan on an autograd Variable for inference.
// The result is a fresh Variable on the input's context with requires_grad
// false: gradient-aware capture remains on the eager autograd path.
pub fn (p &Plan[T]) forward_variable(input &autograd.Variable[T]) !&autograd.Variable[T] {
	output := p.run(input.value)!
	return input.context.variable(output, requires_grad: false)
}
