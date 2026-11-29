module quantization

import vtl
import vtl.nn.internal
import vtl.nn.models

// QuantizedStepKind identifies one replayable inference step.
pub enum QuantizedStepKind {
	linear
	relu
	sigmoid
}

// QuantizedStep holds a converted Linear layer or an activation.
pub struct QuantizedStep {
pub:
	kind   QuantizedStepKind
	linear &QuantizedLinearLayer = unsafe { nil }
}

// QuantizedSequential is a forward-only INT8 inference model converted from
// an f32 Sequential containing Linear, ReLU, and Sigmoid layers. Input
// activation parameters must be calibrated by the caller.
pub struct QuantizedSequential {
pub:
	steps []QuantizedStep
}

// quantize_sequential_f32 converts supported layers in order. `InputLayer`
// entries are skipped; any other layer type fails explicitly rather than
// being silently dropped or executed on CPU.
pub fn quantize_sequential_f32(nn &models.Sequential[f32], input_params QuantizationParams,
	qmin i8, qmax i8) !&QuantizedSequential {
	validate_params(input_params)!
	mut steps := []QuantizedStep{}
	for i, layer in nn.info.layers {
		layer_type := if i < nn.info.layer_types.len && nn.info.layer_types[i] != '' {
			nn.info.layer_types[i]
		} else {
			layer.type_name
		}
		match layer_type {
			'InputLayer' { continue }
			'LinearLayer' {
				variables := layer.variables()
				if variables.len != 2 {
					return error('quantized Sequential: LinearLayer at ${i} must have weights and bias')
				}
				steps << QuantizedStep{
					kind:   .linear
					linear: quantize_linear_layer_f32(variables[0].value, variables[1].value,
						input_params, qmin, qmax)!
				}
			}
			'ReLULayer' { steps << QuantizedStep{ kind: .relu } }
			'SigmoidLayer' { steps << QuantizedStep{ kind: .sigmoid } }
			else {
				return error('quantized Sequential: unsupported layer ${layer_type} at index ${i}')
			}
		}
	}
	if steps.len == 0 {
		return error('quantized Sequential: model has no convertible layers')
	}
	return &QuantizedSequential{ steps: steps }
}

// step_count reports the number of converted inference steps.
pub fn (q &QuantizedSequential) step_count() int {
	return q.steps.len
}

// forward runs the converted model on CPU-resident f32 tensors. Activations
// reuse the caller's input parameters at each Linear boundary.
pub fn (q &QuantizedSequential) forward(input &vtl.Tensor[f32]) !&vtl.Tensor[f32] {
	mut current := input
	for step in q.steps {
		match step.kind {
			.linear { current = step.linear.forward(current)! }
			.relu { current = internal.relu(current) }
			.sigmoid { current = internal.sigmoid(current) }
		}
	}
	return current
}
