module models

import json2
import os
import vtl
import vtl.autograd
import vtl.nn.optimizers
import vtl.nn.types
import encoding.base64
import math

const model_version = '1.0'

// SerializationError represents errors during model save/load operations.
pub struct SerializationError {
	msg string
}

// msg exposes this operation as part of the public API.
pub fn (e &SerializationError) msg() string {
	return e.msg
}

// ModelMetadata stores training metadata for checkpoints.
pub struct ModelMetadata {
pub:
	epoch    int
	loss     f64
	saved_at string
	version  string = model_version
}

// LayerDef defines a single layer's type and configuration for reconstruction.
struct LayerDef {
mut:
	layer_type string
	in_shape   []int
	config     map[string]int
}

// SerializedLayer contains layer data for a single layer.
struct SerializedLayer {
mut:
	weights           map[string]string // base64 encoded
	module_parameters map[string]string // named module parameters, base64 encoded
	module_buffers    map[string]string // named module buffers, base64 encoded
}

// OptimizerData stores optimizer-specific state for serialization.
struct OptimizerData {
mut:
	optimizer_type string
	learning_rate  f64
	config         map[string]f64
	moments        map[string]string // base64 encoded
}

// ModelFile is the complete serialized model format.
struct ModelFile {
pub mut:
	version    string
	layers     []LayerDef
	layer_data []SerializedLayer
	optimizer  OptimizerData
	metadata   ModelMetadata
}

fn (nn &Sequential[T]) layer_type_at(index int, layer types.Layer[T]) string {
	if index < nn.info.layer_types.len && nn.info.layer_types[index] != '' {
		return nn.info.layer_types[index]
	}
	return typeof(layer).name
}

fn (nn &Sequential[T]) layer_config_at(index int) map[string]int {
	if index < nn.info.layer_configs.len {
		return nn.info.layer_configs[index].clone()
	}
	return map[string]int{}
}

fn is_erased_layer_type(name string) bool {
	return name == '' || name == 'Layer' || name.starts_with('Layer[') || name.contains('types.Layer[')
}

fn set_config_default(mut config map[string]int, key string, value int) {
	if key !in config {
		config[key] = value
	}
}

fn shape_value(shape []int, index int, fallback int) int {
	if index < shape.len {
		return shape[index]
	}
	return fallback
}

fn encode_layer_var[T](mut weights map[string]string, vars []&autograd.Variable[T], index int, key string) ! {
	if index < vars.len {
		weights[key] = encode_tensor[T](vars[index].value)!
	}
}

fn (nn &Sequential[T]) validate_adam_parameters(optimizer &optimizers.AdamOptimizer[T]) ! {
	mut parameter_index := 0
	for layer in nn.info.layers {
		for parameter in layer.variables() {
			if parameter_index >= optimizer.params.len
				|| voidptr(parameter) != voidptr(optimizer.params[parameter_index]) {
				return error('training checkpoint: Adam parameters must belong to this model in layer order')
			}
			parameter_index++
		}
	}
	if parameter_index != optimizer.params.len {
		return error('training checkpoint: Adam parameter count does not match this model')
	}
}

fn (nn &Sequential[T]) validate_sgd_parameters(optimizer &optimizers.SgdOptimizer[T]) ! {
	mut parameter_index := 0
	for layer in nn.info.layers {
		for parameter in layer.variables() {
			if parameter_index >= optimizer.params.len
				|| voidptr(parameter) != voidptr(optimizer.params[parameter_index]) {
				return error('training checkpoint: SGD parameters must belong to this model in layer order')
			}
			parameter_index++
		}
	}
	if parameter_index != optimizer.params.len {
		return error('training checkpoint: SGD parameter count does not match this model')
	}
}

fn (nn &Sequential[T]) validate_adamw_parameters(optimizer &optimizers.AdamWOptimizer[T]) ! {
	mut parameter_index := 0
	for layer in nn.info.layers {
		for parameter in layer.variables() {
			if parameter_index >= optimizer.params.len
				|| voidptr(parameter) != voidptr(optimizer.params[parameter_index]) {
				return error('training checkpoint: AdamW parameters must belong to this model in layer order')
			}
			parameter_index++
		}
	}
	if parameter_index != optimizer.params.len {
		return error('training checkpoint: AdamW parameter count does not match this model')
	}
}

fn (nn &Sequential[T]) validate_rmsprop_parameters(optimizer &optimizers.RMSPropOptimizer[T]) ! {
	mut parameter_index := 0
	for layer in nn.info.layers {
		for parameter in layer.variables() {
			if parameter_index >= optimizer.params.len
				|| voidptr(parameter) != voidptr(optimizer.params[parameter_index]) {
				return error('training checkpoint: RMSProp parameters must belong to this model in layer order')
			}
			parameter_index++
		}
	}
	if parameter_index != optimizer.params.len {
		return error('training checkpoint: RMSProp parameter count does not match this model')
	}
}

fn (nn &Sequential[T]) validate_adagrad_parameters(optimizer &optimizers.AdaGradOptimizer[T]) ! {
	mut parameter_index := 0
	for layer in nn.info.layers {
		for parameter in layer.variables() {
			if parameter_index >= optimizer.params.len
				|| voidptr(parameter) != voidptr(optimizer.params[parameter_index]) {
				return error('training checkpoint: AdaGrad parameters must belong to this model in layer order')
			}
			parameter_index++
		}
	}
	if parameter_index != optimizer.params.len {
		return error('training checkpoint: AdaGrad parameter count does not match this model')
	}
}

fn (nn &Sequential[T]) validate_nadam_parameters(optimizer &optimizers.NAdamOptimizer[T]) ! {
	mut parameter_index := 0
	for layer in nn.info.layers {
		for parameter in layer.variables() {
			if parameter_index >= optimizer.params.len
				|| voidptr(parameter) != voidptr(optimizer.params[parameter_index]) {
				return error('training checkpoint: NAdam parameters must belong to this model in layer order')
			}
			parameter_index++
		}
	}
	if parameter_index != optimizer.params.len {
		return error('training checkpoint: NAdam parameter count does not match this model')
	}
}

fn (nn &Sequential[T]) validate_radam_parameters(optimizer &optimizers.RAdamOptimizer[T]) ! {
	mut parameter_index := 0
	for layer in nn.info.layers {
		for parameter in layer.variables() {
			if parameter_index >= optimizer.params.len
				|| voidptr(parameter) != voidptr(optimizer.params[parameter_index]) {
				return error('training checkpoint: RAdam parameters must belong to this model in layer order')
			}
			parameter_index++
		}
	}
	if parameter_index != optimizer.params.len {
		return error('training checkpoint: RAdam parameter count does not match this model')
	}
}

// save saves a Sequential model's weights to a JSON file.
// Does NOT save optimizer state - use save_checkpoint for full state.
pub fn (nn &Sequential[T]) save(path string) ! {
	nn.save_checkpoint(path, 0, 0.0)!
}

// save_checkpoint saves a Sequential model's weights and training metadata to a JSON file.
pub fn (nn &Sequential[T]) save_checkpoint(path string, epoch int, loss f64) ! {
	nn.save_checkpoint_with_optimizer(path, epoch, loss, OptimizerData{})!
}

// save_training_checkpoint stores model weights and Adam state for training resume.
pub fn (nn &Sequential[T]) save_training_checkpoint(path string, epoch int, loss f64,
	optimizer &optimizers.AdamOptimizer[T]) ! {
	nn.validate_adam_parameters(optimizer)!
	if optimizer.params.len == 0 || optimizer.params.len != optimizer.first_moments.len
		|| optimizer.params.len != optimizer.second_moments.len {
		return error('save_training_checkpoint: build Adam parameters before saving')
	}
	mut moments := map[string]string{}
	for i, parameter in optimizer.params {
		if optimizer.first_moments[i].shape != parameter.value.shape
			|| optimizer.second_moments[i].shape != parameter.value.shape {
			return error('save_training_checkpoint: Adam moment shape mismatch at parameter ${i}')
		}
		moments['moment_${i}'] = encode_tensor[T](optimizer.first_moments[i])!
		moments['second_moment_${i}'] = encode_tensor[T](optimizer.second_moments[i])!
	}
	config := optimizer.checkpoint_config()
	optimizer.validate_checkpoint_state(config, optimizer.first_moments, optimizer.second_moments)!
	state := OptimizerData{
		optimizer_type: 'AdamOptimizer'
		learning_rate:  config['learning_rate']
		config:         config
		moments:        moments
	}
	nn.save_checkpoint_with_optimizer(path, epoch, loss, state)!
}

// save_sgd_training_checkpoint stores model weights and SGD momentum state for
// an exact training resume.
pub fn (nn &Sequential[T]) save_sgd_training_checkpoint(path string, epoch int, loss f64,
	optimizer &optimizers.SgdOptimizer[T]) ! {
	nn.validate_sgd_parameters(optimizer)!
	if optimizer.params.len == 0 {
		return error('save_sgd_training_checkpoint: build SGD parameters before saving')
	}
	config := optimizer.checkpoint_config()
	optimizer.validate_checkpoint_state(config, optimizer.momentum_buffers)!
	mut moments := map[string]string{}
	for i, momentum in optimizer.momentum_buffers {
		moments['momentum_${i}'] = encode_tensor[T](momentum)!
	}
	state := OptimizerData{
		optimizer_type: 'SgdOptimizer'
		learning_rate:  config['learning_rate']
		config:         config
		moments:        moments
	}
	nn.save_checkpoint_with_optimizer(path, epoch, loss, state)!
}

// save_rmsprop_training_checkpoint stores model weights and RMSProp state for
// an exact training resume.
pub fn (nn &Sequential[T]) save_rmsprop_training_checkpoint(path string, epoch int, loss f64,
	optimizer &optimizers.RMSPropOptimizer[T]) ! {
	nn.validate_rmsprop_parameters(optimizer)!
	if optimizer.params.len == 0 || optimizer.params.len != optimizer.sq_avg.len {
		return error('save_rmsprop_training_checkpoint: build RMSProp parameters before saving')
	}
	config := optimizer.checkpoint_config()
	optimizer.validate_checkpoint_state(config, optimizer.sq_avg)!
	mut moments := map[string]string{}
	for i, sq_avg in optimizer.sq_avg {
		moments['sq_avg_${i}'] = encode_tensor[T](sq_avg)!
	}
	state := OptimizerData{
		optimizer_type: 'RMSPropOptimizer'
		learning_rate:  config['learning_rate']
		config:         config
		moments:        moments
	}
	nn.save_checkpoint_with_optimizer(path, epoch, loss, state)!
}

// save_adagrad_training_checkpoint stores model weights and AdaGrad state for
// an exact training resume.
pub fn (nn &Sequential[T]) save_adagrad_training_checkpoint(path string, epoch int, loss f64,
	optimizer &optimizers.AdaGradOptimizer[T]) ! {
	nn.validate_adagrad_parameters(optimizer)!
	if optimizer.params.len == 0 || optimizer.params.len != optimizer.accumulated_sq_grads.len {
		return error('save_adagrad_training_checkpoint: build AdaGrad parameters before saving')
	}
	config := optimizer.checkpoint_config()
	optimizer.validate_checkpoint_state(config, optimizer.accumulated_sq_grads)!
	mut moments := map[string]string{}
	for i, accumulator in optimizer.accumulated_sq_grads {
		moments['accumulated_sq_grad_${i}'] = encode_tensor[T](accumulator)!
	}
	state := OptimizerData{
		optimizer_type: 'AdaGradOptimizer'
		learning_rate:  config['learning_rate']
		config:         config
		moments:        moments
	}
	nn.save_checkpoint_with_optimizer(path, epoch, loss, state)!
}

// save_nadam_training_checkpoint stores model weights and complete NAdam state.
pub fn (nn &Sequential[T]) save_nadam_training_checkpoint(path string, epoch int, loss f64,
	optimizer &optimizers.NAdamOptimizer[T]) ! {
	nn.validate_nadam_parameters(optimizer)!
	if optimizer.params.len == 0 || optimizer.params.len != optimizer.first_moments.len
		|| optimizer.params.len != optimizer.second_moments.len {
		return error('save_nadam_training_checkpoint: build NAdam parameters before saving')
	}
	mut moments := map[string]string{}
	for i, parameter in optimizer.params {
		if optimizer.first_moments[i].shape != parameter.value.shape
			|| optimizer.second_moments[i].shape != parameter.value.shape {
			return error('save_nadam_training_checkpoint: moment shape mismatch at parameter ${i}')
		}
		moments['moment_${i}'] = encode_tensor[T](optimizer.first_moments[i])!
		moments['second_moment_${i}'] = encode_tensor[T](optimizer.second_moments[i])!
	}
	config := optimizer.checkpoint_config()
	optimizer.validate_checkpoint_state(config, optimizer.first_moments, optimizer.second_moments)!
	state := OptimizerData{
		optimizer_type: 'NAdamOptimizer'
		learning_rate:  config['learning_rate']
		config:         config
		moments:        moments
	}
	nn.save_checkpoint_with_optimizer(path, epoch, loss, state)!
}

// save_radam_training_checkpoint stores model weights and complete RAdam state.
pub fn (nn &Sequential[T]) save_radam_training_checkpoint(path string, epoch int, loss f64,
	optimizer &optimizers.RAdamOptimizer[T]) ! {
	nn.validate_radam_parameters(optimizer)!
	if optimizer.params.len == 0 || optimizer.params.len != optimizer.first_moments.len
		|| optimizer.params.len != optimizer.second_moments.len {
		return error('save_radam_training_checkpoint: build RAdam parameters before saving')
	}
	mut moments := map[string]string{}
	for i, parameter in optimizer.params {
		if optimizer.first_moments[i].shape != parameter.value.shape
			|| optimizer.second_moments[i].shape != parameter.value.shape {
			return error('save_radam_training_checkpoint: moment shape mismatch at parameter ${i}')
		}
		moments['moment_${i}'] = encode_tensor[T](optimizer.first_moments[i])!
		moments['second_moment_${i}'] = encode_tensor[T](optimizer.second_moments[i])!
	}
	config := optimizer.checkpoint_config()
	optimizer.validate_checkpoint_state(config, optimizer.first_moments, optimizer.second_moments)!
	state := OptimizerData{
		optimizer_type: 'RAdamOptimizer'
		learning_rate:  config['learning_rate']
		config:         config
		moments:        moments
	}
	nn.save_checkpoint_with_optimizer(path, epoch, loss, state)!
}

// save_adamw_training_checkpoint stores model weights and AdamW state for a
// resumable training checkpoint.
pub fn (nn &Sequential[T]) save_adamw_training_checkpoint(path string, epoch int, loss f64,
	optimizer &optimizers.AdamWOptimizer[T]) ! {
	nn.validate_adamw_parameters(optimizer)!
	if optimizer.params.len == 0 || optimizer.params.len != optimizer.first_moments.len
		|| optimizer.params.len != optimizer.second_moments.len {
		return error('save_adamw_training_checkpoint: build AdamW parameters before saving')
	}
	mut moments := map[string]string{}
	for i, parameter in optimizer.params {
		if optimizer.first_moments[i].shape != parameter.value.shape
			|| optimizer.second_moments[i].shape != parameter.value.shape {
			return error('save_adamw_training_checkpoint: moment shape mismatch at parameter ${i}')
		}
		moments['moment_${i}'] = encode_tensor[T](optimizer.first_moments[i])!
		moments['second_moment_${i}'] = encode_tensor[T](optimizer.second_moments[i])!
	}
	config := optimizer.checkpoint_config()
	optimizer.validate_checkpoint_state(config, optimizer.first_moments, optimizer.second_moments)!
	state := OptimizerData{
		optimizer_type: 'AdamWOptimizer'
		learning_rate:  config['learning_rate']
		config:         config
		moments:        moments
	}
	nn.save_checkpoint_with_optimizer(path, epoch, loss, state)!
}

fn (nn &Sequential[T]) save_checkpoint_with_optimizer(path string, epoch int, loss f64,
	opt_state OptimizerData) ! {
	mut layer_defs := []LayerDef{}
	mut layer_data := []SerializedLayer{}

	for i, layer in nn.info.layers {
		layer_type := nn.layer_type_at(i, layer)
		mut config := nn.layer_config_at(i)
		mut weights := map[string]string{}
		mut module_parameters := map[string]string{}
		mut module_buffers := map[string]string{}
		vars := layer.variables()
		for parameter in layer.registered_parameters() {
			module_parameters[parameter.name] = encode_tensor[T](parameter.value.value)!
		}
		for buffer in layer.registered_buffers() {
			module_buffers[buffer.name] = encode_tensor[T](buffer.value)!
		}

		// Capture input shape from previous layer or default
		in_shape := if i > 0 {
			nn.info.layers[i - 1].output_shape()
		} else {
			[]int{}
		}

		// Extract layer-specific configuration and weights
		match layer_type {
			'LinearLayer' {
				if vars.len > 0 {
					set_config_default(mut config, 'out_features', shape_value(vars[0].value.shape,
						0, 0))
					set_config_default(mut config, 'in_features', shape_value(vars[0].value.shape,
						1, 0))
				}
				encode_layer_var[T](mut weights, vars, 0, 'weight')!
				encode_layer_var[T](mut weights, vars, 1, 'bias')!
			}
			'ReLULayer', 'SigmoidLayer', 'TanhLayer', 'LeakyReLULayer', 'ELULayer', 'SwishLayer',
			'MishLayer', 'GELULayer', 'GeluLayer', 'SoftplusLayer', 'SELULayer', 'HardSwishLayer' {
				// Activation layers have no weights - they just copy shapes
			}
			'BatchNorm1DLayer' {
				if vars.len > 0 {
					set_config_default(mut config, 'num_features', shape_value(vars[0].value.shape,
						1, 0))
				}
				encode_layer_var[T](mut weights, vars, 0, 'gamma')!
				encode_layer_var[T](mut weights, vars, 1, 'beta')!
			}
			'EmbeddingLayer' {
				if vars.len > 0 {
					set_config_default(mut config, 'vocab_size', shape_value(vars[0].value.shape,
						0, 0))
					set_config_default(mut config, 'embedding_dim', shape_value(vars[0].value.shape,
						1, 0))
				}
				encode_layer_var[T](mut weights, vars, 0, 'weight')!
			}
			'Conv2DLayer' {
				if vars.len > 0 {
					set_config_default(mut config, 'out_channels', shape_value(vars[0].value.shape,
						0, 0))
					set_config_default(mut config, 'in_channels', shape_value(vars[0].value.shape,
						1, 0))
					set_config_default(mut config, 'kernel_h', shape_value(vars[0].value.shape, 2,
						0))
					set_config_default(mut config, 'kernel_w', shape_value(vars[0].value.shape, 3,
						0))
				}
				set_config_default(mut config, 'stride_h', 1)
				set_config_default(mut config, 'stride_w', 1)
				encode_layer_var[T](mut weights, vars, 0, 'weight')!
				encode_layer_var[T](mut weights, vars, 1, 'bias')!
			}
			'LSTMLayer' {
				if vars.len > 1 {
					set_config_default(mut config, 'input_size', shape_value(vars[0].value.shape,
						1, 0))
					set_config_default(mut config, 'hidden_size', shape_value(vars[1].value.shape,
						1, 0))
				}
				set_config_default(mut config, 'num_layers', 1)
				encode_layer_var[T](mut weights, vars, 0, 'w_ih')!
				encode_layer_var[T](mut weights, vars, 1, 'w_hh')!
				encode_layer_var[T](mut weights, vars, 2, 'b_ih')!
				encode_layer_var[T](mut weights, vars, 3, 'b_hh')!
			}
			'GRULayer' {
				if vars.len > 1 {
					set_config_default(mut config, 'input_size', shape_value(vars[0].value.shape,
						1, 0))
					set_config_default(mut config, 'hidden_size', shape_value(vars[1].value.shape,
						1, 0))
				}
				encode_layer_var[T](mut weights, vars, 0, 'w_ih')!
				encode_layer_var[T](mut weights, vars, 1, 'w_hh')!
				encode_layer_var[T](mut weights, vars, 2, 'b_ih')!
				encode_layer_var[T](mut weights, vars, 3, 'b_hh')!
			}
			'MultiHeadAttentionLayer' {
				if vars.len > 0 {
					set_config_default(mut config, 'embed_dim', shape_value(vars[0].value.shape, 0,
						0))
				}
				set_config_default(mut config, 'num_heads', 1)
				encode_layer_var[T](mut weights, vars, 0, 'w_q')!
				encode_layer_var[T](mut weights, vars, 1, 'w_k')!
				encode_layer_var[T](mut weights, vars, 2, 'w_v')!
				encode_layer_var[T](mut weights, vars, 3, 'w_o')!
			}
			'LayerNormLayer' {
				if vars.len > 0 {
					for j, dim in vars[0].value.shape {
						set_config_default(mut config, 'normalized_shape_${j}', dim)
					}
					encode_layer_var[T](mut weights, vars, 0, 'gamma')!
					encode_layer_var[T](mut weights, vars, 1, 'beta')!
				}
			}
			'GroupNormLayer' {
				if vars.len > 0 {
					encode_layer_var[T](mut weights, vars, 0, 'gamma')!
					encode_layer_var[T](mut weights, vars, 1, 'beta')!
				}
			}
			'RMSNormLayer' {
				if vars.len > 0 {
					for j, dim in vars[0].value.shape {
						set_config_default(mut config, 'normalized_shape_${j}', dim)
					}
					encode_layer_var[T](mut weights, vars, 0, 'weight')!
				}
			}
			'FlattenLayer' {
				// Flatten has no weights
			}
			'MaxPool2DLayer', 'AvgPool2DLayer', 'GlobalAvgPool2DLayer' {
				// Pooling layers have no weights
			}
			'DropoutLayer' {
				// Dropout has no weights during inference
			}
			'InputLayer' {
				// Input layer has no weights
			}
			else {
				// For unknown layers, just extract variables if any exist
				for j, v in vars {
					key := 'var_${j}'
					weights[key] = encode_tensor[T](v.value)!
				}
			}
		}

		layer_defs << LayerDef{
			layer_type: layer_type
			in_shape:   in_shape
			config:     config
		}
		layer_data << SerializedLayer{
			weights:           weights
			module_parameters: module_parameters
			module_buffers:    module_buffers
		}
	}

	// Create metadata with current timestamp
	metadata := ModelMetadata{
		epoch:    epoch
		loss:     loss
		saved_at: 'vtl_checkpoint'
	}

	model := ModelFile{
		version:    model_version
		layers:     layer_defs
		layer_data: layer_data
		optimizer:  opt_state
		metadata:   metadata
	}

	os.write_file(path, json2.encode(model, escape_unicode: true, time_as_unix: true))!
}

// load_training_checkpoint restores model weights, training metadata, and Adam state.
// Build the optimizer with the destination model's parameters before calling this method.
pub fn (mut nn Sequential[T]) load_training_checkpoint(path string,
	mut optimizer &optimizers.AdamOptimizer[T]) !(int, f64) {
	data := os.read_file(path)!
	model := json2.decode[ModelFile](data)!
	if model.version != model_version {
		return error('Model version mismatch: expected ${model_version}, got ${model.version}')
	}
	if model.optimizer.optimizer_type != 'AdamOptimizer' {
		return error('load_training_checkpoint: expected AdamOptimizer state, got ${model.optimizer.optimizer_type}')
	}
	if 'learning_rate' !in model.optimizer.config
		|| model.optimizer.config['learning_rate'] != model.optimizer.learning_rate {
		return error('load_training_checkpoint: Adam learning rate metadata is inconsistent')
	}
	if optimizer.params.len * 2 != model.optimizer.moments.len {
		return error('load_training_checkpoint: optimizer parameter count does not match checkpoint state')
	}
	mut first_moments := []&vtl.Tensor[T]{cap: optimizer.params.len}
	mut second_moments := []&vtl.Tensor[T]{cap: optimizer.params.len}
	for i, parameter in optimizer.params {
		first_key := 'moment_${i}'
		second_key := 'second_moment_${i}'
		if first_key !in model.optimizer.moments || second_key !in model.optimizer.moments {
			return error('load_training_checkpoint: missing Adam moments for parameter ${i}')
		}
		first_moments << decode_tensor[T](model.optimizer.moments[first_key], parameter.value.shape)!
		second_moments << decode_tensor[T](model.optimizer.moments[second_key], parameter.value.shape)!
	}
	nn.validate_adam_parameters(optimizer)!
	optimizer.validate_checkpoint_state(model.optimizer.config, first_moments, second_moments)!
	nn.load_weights(path)!
	optimizer.restore_checkpoint_state(model.optimizer.config, first_moments, second_moments)!
	return model.metadata.epoch, model.metadata.loss
}

// load_sgd_training_checkpoint restores model weights, metadata, and SGD
// momentum state into an optimizer already built from the destination model.
pub fn (mut nn Sequential[T]) load_sgd_training_checkpoint(path string,
	mut optimizer &optimizers.SgdOptimizer[T]) !(int, f64) {
	data := os.read_file(path)!
	model := json2.decode[ModelFile](data)!
	if model.version != model_version {
		return error('Model version mismatch: expected ${model_version}, got ${model.version}')
	}
	if model.optimizer.optimizer_type != 'SgdOptimizer' {
		return error('load_sgd_training_checkpoint: expected SgdOptimizer state, got ${model.optimizer.optimizer_type}')
	}
	if 'learning_rate' !in model.optimizer.config
		|| model.optimizer.config['learning_rate'] != model.optimizer.learning_rate {
		return error('load_sgd_training_checkpoint: SGD learning rate metadata is inconsistent')
	}
	if 'momentum' !in model.optimizer.config {
		return error('load_sgd_training_checkpoint: missing SGD momentum configuration')
	}
	momentum := model.optimizer.config['momentum']
	expected_moments := if momentum > 0 { optimizer.params.len } else { 0 }
	if expected_moments != model.optimizer.moments.len {
		return error('load_sgd_training_checkpoint: optimizer parameter count does not match checkpoint state')
	}
	mut momentum_buffers := []&vtl.Tensor[T]{cap: expected_moments}
	if momentum > 0 {
		for i, parameter in optimizer.params {
			key := 'momentum_${i}'
			if key !in model.optimizer.moments {
				return error('load_sgd_training_checkpoint: missing momentum buffer for parameter ${i}')
			}
			momentum_buffers << decode_tensor[T](model.optimizer.moments[key], parameter.value.shape)!
		}
	}
	nn.validate_sgd_parameters(optimizer)!
	optimizer.validate_checkpoint_state(model.optimizer.config, momentum_buffers)!
	nn.load_weights(path)!
	optimizer.restore_checkpoint_state(model.optimizer.config, momentum_buffers)!
	return model.metadata.epoch, model.metadata.loss
}

// load_rmsprop_training_checkpoint restores model weights, metadata, and RMSProp
// state into an optimizer already built from the destination model.
pub fn (mut nn Sequential[T]) load_rmsprop_training_checkpoint(path string,
	mut optimizer &optimizers.RMSPropOptimizer[T]) !(int, f64) {
	data := os.read_file(path)!
	model := json2.decode[ModelFile](data)!
	if model.version != model_version {
		return error('Model version mismatch: expected ${model_version}, got ${model.version}')
	}
	if model.optimizer.optimizer_type != 'RMSPropOptimizer' {
		return error('load_rmsprop_training_checkpoint: expected RMSPropOptimizer state, got ${model.optimizer.optimizer_type}')
	}
	if 'learning_rate' !in model.optimizer.config
		|| model.optimizer.config['learning_rate'] != model.optimizer.learning_rate {
		return error('load_rmsprop_training_checkpoint: RMSProp learning rate metadata is inconsistent')
	}
	if optimizer.params.len != model.optimizer.moments.len {
		return error('load_rmsprop_training_checkpoint: optimizer parameter count does not match checkpoint state')
	}
	mut sq_avg := []&vtl.Tensor[T]{cap: optimizer.params.len}
	for i, parameter in optimizer.params {
		key := 'sq_avg_${i}'
		if key !in model.optimizer.moments {
			return error('load_rmsprop_training_checkpoint: missing squared-gradient buffer for parameter ${i}')
		}
		sq_avg << decode_tensor[T](model.optimizer.moments[key], parameter.value.shape)!
	}
	nn.validate_rmsprop_parameters(optimizer)!
	optimizer.validate_checkpoint_state(model.optimizer.config, sq_avg)!
	nn.load_weights(path)!
	optimizer.restore_checkpoint_state(model.optimizer.config, sq_avg)!
	return model.metadata.epoch, model.metadata.loss
}

// load_adagrad_training_checkpoint restores model weights, metadata, and AdaGrad
// state into an optimizer already built from the destination model.
pub fn (mut nn Sequential[T]) load_adagrad_training_checkpoint(path string,
	mut optimizer &optimizers.AdaGradOptimizer[T]) !(int, f64) {
	data := os.read_file(path)!
	model := json2.decode[ModelFile](data)!
	if model.version != model_version {
		return error('Model version mismatch: expected ${model_version}, got ${model.version}')
	}
	if model.optimizer.optimizer_type != 'AdaGradOptimizer' {
		return error('load_adagrad_training_checkpoint: expected AdaGradOptimizer state, got ${model.optimizer.optimizer_type}')
	}
	if 'learning_rate' !in model.optimizer.config
		|| model.optimizer.config['learning_rate'] != model.optimizer.learning_rate {
		return error('load_adagrad_training_checkpoint: AdaGrad learning rate metadata is inconsistent')
	}
	if optimizer.params.len != model.optimizer.moments.len {
		return error('load_adagrad_training_checkpoint: optimizer parameter count does not match checkpoint state')
	}
	mut accumulators := []&vtl.Tensor[T]{cap: optimizer.params.len}
	for i, parameter in optimizer.params {
		key := 'accumulated_sq_grad_${i}'
		if key !in model.optimizer.moments {
			return error('load_adagrad_training_checkpoint: missing accumulated-gradient tensor for parameter ${i}')
		}
		accumulators << decode_tensor[T](model.optimizer.moments[key], parameter.value.shape)!
	}
	nn.validate_adagrad_parameters(optimizer)!
	optimizer.validate_checkpoint_state(model.optimizer.config, accumulators)!
	nn.load_weights(path)!
	optimizer.restore_checkpoint_state(model.optimizer.config, accumulators)!
	return model.metadata.epoch, model.metadata.loss
}

// load_nadam_training_checkpoint restores model weights, metadata, and NAdam state.
pub fn (mut nn Sequential[T]) load_nadam_training_checkpoint(path string,
	mut optimizer &optimizers.NAdamOptimizer[T]) !(int, f64) {
	data := os.read_file(path)!
	model := json2.decode[ModelFile](data)!
	if model.version != model_version {
		return error('Model version mismatch: expected ${model_version}, got ${model.version}')
	}
	if model.optimizer.optimizer_type != 'NAdamOptimizer' {
		return error('load_nadam_training_checkpoint: expected NAdamOptimizer state, got ${model.optimizer.optimizer_type}')
	}
	if 'learning_rate' !in model.optimizer.config
		|| model.optimizer.config['learning_rate'] != model.optimizer.learning_rate {
		return error('load_nadam_training_checkpoint: NAdam learning rate metadata is inconsistent')
	}
	if optimizer.params.len * 2 != model.optimizer.moments.len {
		return error('load_nadam_training_checkpoint: optimizer parameter count does not match checkpoint state')
	}
	mut first_moments := []&vtl.Tensor[T]{cap: optimizer.params.len}
	mut second_moments := []&vtl.Tensor[T]{cap: optimizer.params.len}
	for i, parameter in optimizer.params {
		first_key := 'moment_${i}'
		second_key := 'second_moment_${i}'
		if first_key !in model.optimizer.moments || second_key !in model.optimizer.moments {
			return error('load_nadam_training_checkpoint: missing moments for parameter ${i}')
		}
		first_moments << decode_tensor[T](model.optimizer.moments[first_key], parameter.value.shape)!
		second_moments << decode_tensor[T](model.optimizer.moments[second_key], parameter.value.shape)!
	}
	nn.validate_nadam_parameters(optimizer)!
	optimizer.validate_checkpoint_state(model.optimizer.config, first_moments, second_moments)!
	nn.load_weights(path)!
	optimizer.restore_checkpoint_state(model.optimizer.config, first_moments, second_moments)!
	return model.metadata.epoch, model.metadata.loss
}

// load_radam_training_checkpoint restores model weights, metadata, and RAdam state.
pub fn (mut nn Sequential[T]) load_radam_training_checkpoint(path string,
	mut optimizer &optimizers.RAdamOptimizer[T]) !(int, f64) {
	data := os.read_file(path)!
	model := json2.decode[ModelFile](data)!
	if model.version != model_version {
		return error('Model version mismatch: expected ${model_version}, got ${model.version}')
	}
	if model.optimizer.optimizer_type != 'RAdamOptimizer' {
		return error('load_radam_training_checkpoint: expected RAdamOptimizer state, got ${model.optimizer.optimizer_type}')
	}
	if 'learning_rate' !in model.optimizer.config
		|| model.optimizer.config['learning_rate'] != model.optimizer.learning_rate {
		return error('load_radam_training_checkpoint: RAdam learning rate metadata is inconsistent')
	}
	if optimizer.params.len * 2 != model.optimizer.moments.len {
		return error('load_radam_training_checkpoint: optimizer parameter count does not match checkpoint state')
	}
	mut first_moments := []&vtl.Tensor[T]{cap: optimizer.params.len}
	mut second_moments := []&vtl.Tensor[T]{cap: optimizer.params.len}
	for i, parameter in optimizer.params {
		first_key := 'moment_${i}'
		second_key := 'second_moment_${i}'
		if first_key !in model.optimizer.moments || second_key !in model.optimizer.moments {
			return error('load_radam_training_checkpoint: missing moments for parameter ${i}')
		}
		first_moments << decode_tensor[T](model.optimizer.moments[first_key], parameter.value.shape)!
		second_moments << decode_tensor[T](model.optimizer.moments[second_key], parameter.value.shape)!
	}
	nn.validate_radam_parameters(optimizer)!
	optimizer.validate_checkpoint_state(model.optimizer.config, first_moments, second_moments)!
	nn.load_weights(path)!
	optimizer.restore_checkpoint_state(model.optimizer.config, first_moments, second_moments)!
	return model.metadata.epoch, model.metadata.loss
}

// load_adamw_training_checkpoint restores model weights, metadata, and AdamW
// state into an optimizer built from the destination model.
pub fn (mut nn Sequential[T]) load_adamw_training_checkpoint(path string,
	mut optimizer &optimizers.AdamWOptimizer[T]) !(int, f64) {
	data := os.read_file(path)!
	model := json2.decode[ModelFile](data)!
	if model.version != model_version {
		return error('Model version mismatch: expected ${model_version}, got ${model.version}')
	}
	if model.optimizer.optimizer_type != 'AdamWOptimizer' {
		return error('load_adamw_training_checkpoint: expected AdamWOptimizer state, got ${model.optimizer.optimizer_type}')
	}
	if 'learning_rate' !in model.optimizer.config
		|| model.optimizer.config['learning_rate'] != model.optimizer.learning_rate {
		return error('load_adamw_training_checkpoint: AdamW learning rate metadata is inconsistent')
	}
	if optimizer.params.len * 2 != model.optimizer.moments.len {
		return error('load_adamw_training_checkpoint: optimizer parameter count does not match checkpoint state')
	}
	mut first_moments := []&vtl.Tensor[T]{cap: optimizer.params.len}
	mut second_moments := []&vtl.Tensor[T]{cap: optimizer.params.len}
	for i, parameter in optimizer.params {
		first_key := 'moment_${i}'
		second_key := 'second_moment_${i}'
		if first_key !in model.optimizer.moments || second_key !in model.optimizer.moments {
			return error('load_adamw_training_checkpoint: missing moments for parameter ${i}')
		}
		first_moments << decode_tensor[T](model.optimizer.moments[first_key], parameter.value.shape)!
		second_moments << decode_tensor[T](model.optimizer.moments[second_key], parameter.value.shape)!
	}
	nn.validate_adamw_parameters(optimizer)!
	optimizer.validate_checkpoint_state(model.optimizer.config, first_moments, second_moments)!
	nn.load_weights(path)!
	optimizer.restore_checkpoint_state(model.optimizer.config, first_moments, second_moments)!
	return model.metadata.epoch, model.metadata.loss
}

// load_checkpoint restores a Sequential model's weights and training metadata from a JSON file.
// Returns the epoch and loss from the checkpoint.
// NOTE: The model must already be constructed with the same architecture.
// This method loads weights into an existing model.
pub fn Sequential.load_checkpoint[T](path string) !(int, f64) {
	data := os.read_file(path)!
	model := json2.decode[ModelFile](data)!

	// Version compatibility check
	if model.version != model_version {
		return error('Model version mismatch: expected ${model_version}, got ${model.version}')
	}

	return model.metadata.epoch, model.metadata.loss
}

// load_weights restores weights into an existing model.
// The model's layers must already be constructed in the same order as when saved.
pub fn (nn &Sequential[T]) load_weights(path string) ! {
	data := os.read_file(path)!
	model := json2.decode[ModelFile](data)!

	// Version check
	if model.version != model_version {
		return error('Model version mismatch: expected ${model_version}, got ${model.version}')
	}

	// Validate layer count matches
	if model.layers.len != nn.info.layers.len {
		return error('Layer count mismatch: model has ${nn.info.layers.len}, checkpoint has ${model.layers.len}')
	}
	if model.layer_data.len != model.layers.len {
		return error('Layer data count mismatch: expected ${model.layers.len}, got ${model.layer_data.len}')
	}

	for i, layer in nn.info.layers {
		layer_def := model.layers[i]

		// Validate layer type
		saved_type := layer_def.layer_type
		current_type := nn.layer_type_at(i, layer)
		if !is_erased_layer_type(current_type) && saved_type != current_type {
			return error('Layer ${i} type mismatch: expected ${saved_type}, got ${current_type}')
		}

		serialized := model.layer_data[i]
		validate_registered_module_state_keys[T](layer, serialized, i)!
		vars := layer.variables()
		for j := 0; j < vars.len; j++ {
			mut v := vars[j]

			// Determine the correct key based on layer type
			weight_key := match saved_type {
				'LinearLayer' {
					if j == 0 { 'weight' } else { 'bias' }
				}
				'BatchNorm1DLayer' {
					if j == 0 {
						'gamma'
					} else if j == 1 {
						'beta'
					} else {
						'var_${j}'
					}
				}
				'LSTMLayer' {
					if j == 0 {
						'w_ih'
					} else if j == 1 {
						'w_hh'
					} else if j == 2 {
						'b_ih'
					} else {
						'b_hh'
					}
				}
				'GRULayer' {
					if j == 0 {
						'w_ih'
					} else if j == 1 {
						'w_hh'
					} else if j == 2 {
						'b_ih'
					} else {
						'b_hh'
					}
				}
				'MultiHeadAttentionLayer' {
					if j == 0 {
						'w_q'
					} else if j == 1 {
						'w_k'
					} else if j == 2 {
						'w_v'
					} else {
						'w_o'
					}
				}
				'LayerNormLayer' {
					if j == 0 { 'gamma' } else { 'beta' }
				}
				'GroupNormLayer' {
					if j == 0 { 'gamma' } else { 'beta' }
				}
				'RMSNormLayer' {
					'weight'
				}
				else {
					'var_${j}'
				}
			}

			if weight_key !in serialized.weights {
				return error('Missing weight ${weight_key} for layer ${i}')
			}

			encoded := serialized.weights[weight_key]
			tensor_data := decode_tensor[T](encoded, v.value.shape)!

			// Verify shape matches
			if tensor_data.shape != v.value.shape {
				return error('Weight shape mismatch for layer ${i} ${weight_key}: expected ${v.value.shape}, got ${tensor_data.shape}')
			}

			// Copy data into variable's value tensor
			mut var_target := v.value
			copy_checkpoint_tensor_data[T](tensor_data, mut var_target)
		}
		restore_registered_module_state[T](layer, serialized)!
	}
}

fn validate_registered_module_state_keys[T](layer types.Layer[T], serialized SerializedLayer, index int) ! {
	parameters := layer.registered_parameters()
	if serialized.module_parameters.len != parameters.len {
		return error('Registered parameter count mismatch for layer ${index}: expected ${parameters.len}, got ${serialized.module_parameters.len}')
	}
	for parameter in parameters {
		if parameter.name !in serialized.module_parameters {
			return error('Missing registered parameter ${parameter.name} for layer ${index}')
		}
	}
	buffers := layer.registered_buffers()
	if serialized.module_buffers.len != buffers.len {
		return error('Registered buffer count mismatch for layer ${index}: expected ${buffers.len}, got ${serialized.module_buffers.len}')
	}
	for buffer in buffers {
		if buffer.name !in serialized.module_buffers {
			return error('Missing registered buffer ${buffer.name} for layer ${index}')
		}
	}
}

fn restore_registered_module_state[T](layer types.Layer[T], serialized SerializedLayer) ! {
	for parameter in layer.registered_parameters() {
		mut target := parameter.value.value
		tensor_data := decode_tensor[T](serialized.module_parameters[parameter.name], target.shape)!
		copy_checkpoint_tensor_data[T](tensor_data, mut target)
	}
	for buffer in layer.registered_buffers() {
		mut buffer_target := buffer.value
		tensor_data := decode_tensor[T](serialized.module_buffers[buffer.name], buffer_target.shape)!
		copy_checkpoint_tensor_data[T](tensor_data, mut buffer_target)
	}
}

fn tensor_is_layout_contiguous[T](t &vtl.Tensor[T]) bool {
	return if t.memory == .col_major {
		t.is_col_major_contiguous()
	} else {
		t.is_row_major_contiguous()
	}
}

fn can_direct_copy_tensor_data[T](source &vtl.Tensor[T], target &vtl.Tensor[T]) bool {
	return source.memory == target.memory && tensor_is_layout_contiguous[T](source)
		&& tensor_is_layout_contiguous[T](target) && source.data.data.len == source.size()
		&& target.data.data.len == target.size()
}

fn copy_checkpoint_tensor_data[T](source &vtl.Tensor[T], mut target &vtl.Tensor[T]) {
	if can_direct_copy_tensor_data[T](source, target) {
		for i in 0 .. source.size() {
			target.data.data[i] = source.data.data[i]
		}
	} else {
		for i in 0 .. source.size() {
			target.set_nth(i, source.get_nth(i))
		}
	}
}

// These functions are kept for potential future use
// load_optimizer_state restores Adam optimizer state (moments) from a checkpoint.
// pub fn (mut opt optimizers.AdamOptimizer[T]) load_state(path string) ! {
// 	data := os.read_file(path)!
// 	model := json.decode(ModelFile, data)!
//
// 	if model.optimizer.optimizer_type != 'AdamOptimizer' {
// 		return error('Optimizer type mismatch: expected AdamOptimizer, got ${model.optimizer.optimizer_type}')
// 	}
//
// 	// Load beta states if present
// 	if model.optimizer.config.len > 0 {
// 		if 'beta1_t' in model.optimizer.config {
// 			opt.beta1_t = model.optimizer.config['beta1_t']
// 		}
// 		if 'beta2_t' in model.optimizer.config {
// 			opt.beta2_t = model.optimizer.config['beta2_t']
// 		}
// 	}
//
// 	// Load moments for each parameter
// 	for i, _ in opt.params {
// 		key_m := 'moment_${i}'
// 		key_v := 'second_moment_${i}'
// 		if key_m in model.optimizer.moments && i < opt.first_moments.len {
// 			moment_data := decode_tensor[T](model.optimizer.moments[key_m], opt.first_moments[i].shape)!
// 			for j in 0 .. moment_data.size() {
// 				opt.first_moments[i].set_nth(j, moment_data.get_nth(j))
// 			}
// 		}
// 		if key_v in model.optimizer.moments && i < opt.second_moments.len {
// 			snd_moment_data := decode_tensor[T](model.optimizer.moments[key_v], opt.second_moments[i].shape)!
// 			for j in 0 .. snd_moment_data.size() {
// 				opt.second_moments[i].set_nth(j, snd_moment_data.get_nth(j))
// 			}
// 		}
// 	}
// }

// encode_tensor converts a tensor to a string encoding with shape.
fn encode_tensor[T](t &vtl.Tensor[T]) !string {
	shape := t.shape
	mut data := []f64{}
	direct_contiguous := tensor_is_layout_contiguous[T](t) && t.data.data.len == t.size()
	if direct_contiguous {
		for val in t.data.data {
			data << f64(val)
		}
	} else {
		for i in 0 .. t.size() {
			data << f64(t.get_nth(i))
		}
	}
	// Encode shape as comma-separated
	mut shape_parts := []string{cap: shape.len}
	for dimension in shape {
		shape_parts << dimension.str()
	}
	shape_str := shape_parts.join(',')
	memory_str := if direct_contiguous && t.memory == .col_major {
		'col_major'
	} else {
		'row_major'
	}
	// Encode data as base64
	mut byte_data := []u8{len: data.len * 8}
	for i, val in data {
		bits := math.f64_bits(val)
		for j in 0 .. 8 {
			byte_data[i * 8 + j] = u8((bits >> (56 - j * 8)) & 0xff)
		}
	}
	encoded := base64.encode(byte_data)
	return '${shape_str};${memory_str}|${encoded}'
}

// decode_tensor decodes a string back to a tensor with the given shape.
fn decode_tensor[T](encoded string, shape []int) !&vtl.Tensor[T] {
	parts := encoded.split('|')
	if parts.len != 2 {
		return error('Invalid tensor encoding: missing shape delimiter')
	}
	shape_parts := parts[0].split(';')
	shape_str := shape_parts[0]
	memory := if shape_parts.len > 1 && shape_parts[1] == 'col_major' {
		vtl.MemoryFormat.col_major
	} else {
		vtl.MemoryFormat.row_major
	}
	data_str := parts[1]

	// Parse shape
	decoded_shape := shape_str.split(',').map(it.int())

	// Verify shape matches expected
	if decoded_shape != shape {
		return error('Shape mismatch: encoded ${decoded_shape}, expected ${shape}')
	}

	// Decode data
	decoded := base64.decode(data_str)
	mut arr := []T{}
	for i := 0; i < decoded.len / 8; i++ {
		mut bits := u64(0)
		for j in 0 .. 8 {
			bits = (bits << 8) | u64(decoded[i * 8 + j])
		}
		arr << vtl.cast[T](math.f64_from_bits(bits))
	}
	return vtl.from_array[T](arr, shape, memory: memory)!
}

// validate_model_compatibility checks if a saved model is compatible with the given layers.
// Returns an error with details if incompatible.
pub fn validate_model_compatibility[T](saved_path string, model_layers []types.Layer[T]) !bool {
	data := os.read_file(saved_path)!
	model := json2.decode[ModelFile](data)!

	if model.version != model_version {
		return error('Model version mismatch: expected ${model_version}, got ${model.version}')
	}

	if model.layers.len != model_layers.len {
		return error('Layer count mismatch: model has ${model_layers.len}, checkpoint has ${model.layers.len}')
	}
	if model.layer_data.len != model.layers.len {
		return error('Layer data count mismatch: expected ${model.layers.len}, got ${model.layer_data.len}')
	}

	for i, layer in model_layers {
		saved_type := model.layers[i].layer_type
		current_type := typeof(layer).name
		if !is_erased_layer_type(current_type) && saved_type != current_type {
			return error('Layer ${i} type mismatch: expected ${saved_type}, got ${current_type}')
		}

		// Check that variable counts match
		saved_vars := model.layer_data[i].weights.len
		current_vars := layer.variables().len
		if saved_vars != current_vars {
			return error('Layer ${i} variable count mismatch: expected ${saved_vars}, got ${current_vars}')
		}
		validate_registered_module_state_keys[T](layer, model.layer_data[i], i)!
	}

	return true
}
