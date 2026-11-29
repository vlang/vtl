module graph

import math
import vtl

// StepKind identifies a replayable elementwise operation. This initial slice
// covers scalar arithmetic chains, which can be fused without changing
// numerical order for the supported operations.
pub enum StepKind {
	add_scalar
	multiply_scalar
}

// Step records one operation in a plan.
pub struct Step {
pub:
	kind  StepKind
	value f64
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
	p.steps << Step{ kind: .add_scalar, value: value }
}

// multiply_scalar appends scalar multiplication.
pub fn (mut p Plan[T]) multiply_scalar(value f64) ! {
	if !is_finite_value(value) {
		return error('graph: scalar must be finite')
	}
	p.steps << Step{ kind: .multiply_scalar, value: value }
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

// optimize fuses adjacent steps of the same kind. Addition chains combine by
// addition and multiplication chains by multiplication. It returns the number
// of removed steps.
pub fn (mut p Plan[T]) optimize() int {
	mut fused := []Step{}
	for step in p.steps {
		if fused.len > 0 && fused.last().kind == step.kind {
			previous := fused.last()
			value := if step.kind == .add_scalar {
				previous.value + step.value
			} else {
				previous.value * step.value
			}
			fused[fused.len - 1] = Step{ kind: previous.kind, value: value }
		} else {
			fused << step
		}
	}
	removed := p.steps.len - fused.len
	p.steps = fused
	return removed
}

// run validates the input shape and replays the plan. Outputs match the
// equivalent eager scalar operations in the same order.
pub fn (p &Plan[T]) run(input &vtl.Tensor[T]) !&vtl.Tensor[T] {
	if input.shape != p.input_shape {
		return error('graph: input shape ${input.shape} does not match plan shape ${p.input_shape}')
	}
	mut current := input
	for step in p.steps {
		scalar := vtl.cast[T](step.value)
		match step.kind {
			.add_scalar {
				current = vtl.add_scalar_promoted[T, T, T](current, scalar)!
			}
			.multiply_scalar {
				current = vtl.multiply_scalar_promoted[T, T, T](current, scalar)!
			}
		}
	}
	return current
}
