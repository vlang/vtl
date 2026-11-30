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
// an f32 Sequential containing Linear, ReLU, and Sigmoid layers. Each Linear
// boundary carries its own calibrated activation parameters, because hidden
// ranges can differ substantially from the network input range.
pub struct QuantizedSequential {
pub:
	steps          []QuantizedStep
	input_features int = -1
}

// layer_display_name keeps error messages readable for layers created by
// constructors that do not carry a `type_name` (most of nn/layers).
fn layer_display_name(layer_type string) string {
	if layer_type == '' {
		return 'unnamed'
	}
	return layer_type
}

// quantize_sequential_f32 converts supported layers in order. `InputLayer`
// entries are skipped; any other layer type fails explicitly rather than
// being silently dropped or executed on CPU. `layer_input_params` must have
// one entry per LinearLayer, in forward order.
pub fn quantize_sequential_f32(nn &models.Sequential[f32], layer_input_params []QuantizationParams,
	qmin i8, qmax i8) !&QuantizedSequential {
	if isnil(nn) || isnil(nn.info) {
		return error('quantized Sequential: model is nil')
	}
	mut linear_count := 0
	for i, layer in nn.info.layers {
		layer_type := if i < nn.info.layer_types.len && nn.info.layer_types[i] != '' {
			nn.info.layer_types[i]
		} else {
			layer.type_name
		}
		if layer_type == 'LinearLayer' {
			linear_count++
		}
	}
	if layer_input_params.len != linear_count {
		return error('quantized Sequential: expected ${linear_count} activation parameter sets for ${linear_count} Linear layers, got ${layer_input_params.len}')
	}
	for params in layer_input_params {
		validate_params(params)!
	}
	mut steps := []QuantizedStep{}
	mut input_features := -1
	mut linear_index := 0
	for i, layer in nn.info.layers {
		layer_type := if i < nn.info.layer_types.len && nn.info.layer_types[i] != '' {
			nn.info.layer_types[i]
		} else {
			layer.type_name
		}
		match layer_type {
			'InputLayer' {
				shape := layer.output_shape()
				if shape.len > 0 {
					input_features = shape[shape.len - 1]
				}
				continue
			}
			'LinearLayer' {
				variables := layer.variables()
				if variables.len != 2 {
					return error('quantized Sequential: LinearLayer at ${i} must have weights and bias')
				}
				params := layer_input_params[linear_index]
				linear_index++
				steps << QuantizedStep{
					kind:   .linear
					linear: quantize_linear_layer_f32(variables[0].value, variables[1].value,
						params, qmin, qmax)!
				}
			}
			'ReLULayer' { steps << QuantizedStep{ kind: .relu } }
			'SigmoidLayer' { steps << QuantizedStep{ kind: .sigmoid } }
			else {
				return error('quantized Sequential: unsupported layer ${layer_display_name(layer_type)} at index ${i}')
			}
		}
	}
	if steps.len == 0 {
		return error('quantized Sequential: model has no convertible layers')
	}
	return &QuantizedSequential{
		steps:          steps
		input_features: input_features
	}
}

// step_count reports the number of converted inference steps.
pub fn (q &QuantizedSequential) step_count() int {
	return q.steps.len
}

// forward runs the converted model on CPU-resident f32 tensors. Activations
// use the calibrated parameters of the Linear boundary being executed.
pub fn (q &QuantizedSequential) forward(input &vtl.Tensor[f32]) !&vtl.Tensor[f32] {
	if input.rank() == 0 {
		return error('quantized Sequential forward: input must have at least one dimension')
	}
	if q.input_features >= 0 && input.shape[input.rank() - 1] != q.input_features {
		return error('quantized Sequential forward: input has ${input.shape[input.rank() - 1]} features, InputLayer expects ${q.input_features}')
	}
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
