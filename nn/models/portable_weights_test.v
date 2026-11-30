module models

import json2
import os
import vtl.autograd
import vtl.nn.layers
import vtl.npy

fn portable_test_dir() !string {
	dir := os.join_path(os.temp_dir(), 'vtl_portable_weights_${os.getpid()}')
	os.mkdir_all(dir)!
	return dir
}

fn portable_test_model(ctx &autograd.Context[f64]) &Sequential[f64] {
	mut model := sequential_from_ctx[f64](ctx)
	model.input([2])
	model.linear(1)
	model.relu()
	variables := model.info.layers[1].variables()
	variables[0].value.set_nth(0, 0.25)
	variables[0].value.set_nth(1, -0.5)
	variables[1].value.set_nth(0, 0.1)
	return model
}

fn portable_f32_test_model(ctx &autograd.Context[f32]) &Sequential[f32] {
	mut model := sequential_from_ctx[f32](ctx)
	model.input([2])
	model.linear(1)
	model.relu()
	variables := model.info.layers[1].variables()
	variables[0].value.set_nth(0, 0.125)
	variables[0].value.set_nth(1, -0.75)
	variables[1].value.set_nth(0, 0.5)
	return model
}

fn test_f32_export_load_round_trip() ! {
	dir := portable_test_dir()!
	defer {
		os.rmdir_all(dir) or {}
	}
	ctx := autograd.ctx[f32]()
	mut model := portable_f32_test_model(ctx)
	manifest := export_portable_weights(model, dir)!
	assert manifest.dtype == 'f32'

	expected_weight := model.info.layers[1].variables()[0].value.to_array()
	expected_bias := model.info.layers[1].variables()[1].value.to_array()
	for variable in model.info.layers[1].variables() {
		for i in 0 .. variable.value.size() {
			variable.value.set_nth(i, 0.0)
		}
	}

	load_portable_weights(mut model, os.join_path(dir, 'manifest.json'))!
	assert model.info.layers[1].variables()[0].value.to_array() == expected_weight
	assert model.info.layers[1].variables()[1].value.to_array() == expected_bias
}

fn test_export_and_load_portable_weights_round_trip() ! {
	dir := portable_test_dir()!
	defer {
		os.rmdir_all(dir) or {}
	}
	ctx := autograd.ctx[f64]()
	mut model := portable_test_model(ctx)

	manifest := export_portable_weights(model, dir)!
	assert manifest.format == 'vtl-portable-weights'
	assert manifest.version == '1.0'
	assert manifest.dtype == 'f64'
	assert manifest.layer_types.len == 3
	assert manifest.weights.len == 2
	assert manifest.weights[0].shape == [1, 2]
	assert os.exists(os.join_path(dir, 'manifest.json'))
	assert os.exists(os.join_path(dir, 'layer_1_param_0.npy'))

	expected_weight := model.info.layers[1].variables()[0].value.to_array()
	expected_bias := model.info.layers[1].variables()[1].value.to_array()
	for variable in model.info.layers[1].variables() {
		for i in 0 .. variable.value.size() {
			variable.value.set_nth(i, 0.0)
		}
	}

	load_portable_weights(mut model, os.join_path(dir, 'manifest.json'))!
	assert model.info.layers[1].variables()[0].value.to_array() == expected_weight
	assert model.info.layers[1].variables()[1].value.to_array() == expected_bias
}

fn test_load_rejects_dtype_mismatch() ! {
	dir := portable_test_dir()!
	defer {
		os.rmdir_all(dir) or {}
	}
	ctx_f64 := autograd.ctx[f64]()
	export_portable_weights(portable_test_model(ctx_f64), dir)!

	ctx_f32 := autograd.ctx[f32]()
	mut model := sequential_from_ctx[f32](ctx_f32)
	model.input([2])
	model.linear(1)
	model.relu()
	load_portable_weights(mut model, os.join_path(dir, 'manifest.json')) or {
		assert err.msg().contains('dtype mismatch')
		return
	}
	assert false, 'f64 weights should not load into an f32 model'
}

fn test_read_portable_manifest_rejects_unknown_version() ! {
	dir := portable_test_dir()!
	defer {
		os.rmdir_all(dir) or {}
	}
	ctx := autograd.ctx[f64]()
	mut manifest := export_portable_weights(portable_test_model(ctx), dir)!
	manifest.version = '9.9'
	path := os.join_path(dir, 'bad_manifest.json')
	os.write_file(path, json2.encode(manifest))!

	read_portable_manifest(path) or {
		assert err.msg().contains('unsupported format or version')
		return
	}
	assert false, 'unknown version should be rejected'
}

fn test_load_rejects_shape_mismatch() ! {
	dir := portable_test_dir()!
	defer {
		os.rmdir_all(dir) or {}
	}
	ctx := autograd.ctx[f64]()
	mut model := portable_test_model(ctx)
	mut manifest := export_portable_weights(model, dir)!
	manifest.weights[0].shape = [1, 3]
	path := os.join_path(dir, 'bad_shape_manifest.json')
	os.write_file(path, json2.encode(manifest))!

	load_portable_weights(mut model, path) or {
		assert err.msg().contains('shape mismatch')
		return
	}
	assert false, 'shape mismatch should be rejected'
}

fn test_load_rejects_parameter_count_mismatch() ! {
	dir := portable_test_dir()!
	defer {
		os.rmdir_all(dir) or {}
	}
	ctx := autograd.ctx[f64]()
	mut model := portable_test_model(ctx)
	mut manifest := export_portable_weights(model, dir)!
	manifest.weights = manifest.weights[..1]
	path := os.join_path(dir, 'short_manifest.json')
	os.write_file(path, json2.encode(manifest))!

	load_portable_weights(mut model, path) or {
		assert err.msg().contains('parameter count mismatch')
		return
	}
	assert false, 'truncated weight list should be rejected'
}

fn test_export_rejects_existing_bundle() ! {
	dir := portable_test_dir()!
	defer {
		os.rmdir_all(dir) or {}
	}
	ctx := autograd.ctx[f64]()
	mut model := portable_test_model(ctx)
	export_portable_weights(model, dir)!

	// A second export must be rejected instead of overwriting part of the
	// first bundle while leaving its old manifest in place.
	variables := model.info.layers[1].variables()
	variables[0].value.set_nth(0, 0.9)
	_ := export_portable_weights(model, dir) or {
		assert err.msg().contains('already contains a bundle')
		tensor := npy.read[f64](os.join_path(dir, 'layer_1_param_0.npy'))!
		assert tensor.get_nth[f64](0) == 0.25
		return
	}
	assert false, 'export into an existing bundle should be rejected'
}

fn test_load_accepts_unknown_destination_layer_type() ! {
	dir := portable_test_dir()!
	defer {
		os.rmdir_all(dir) or {}
	}
	ctx := autograd.ctx[f64]()
	mut src := portable_test_model(ctx)
	export_portable_weights(src, dir)!

	ctx_dst := autograd.ctx[f64]()
	dst_layers := [
		layers.input_layer[f64](ctx_dst, [2]),
		layers.linear_layer[f64](ctx_dst, 2, 1),
		layers.relu_layer[f64](ctx_dst, [1]),
	]
	mut dst := sequential_from_ctx_with_layers[f64](ctx_dst, dst_layers)
	// Layers now report their type names (#924); blank them to model a destination whose
	// layer types are unknown, which load must still accept.
	for i in 0 .. dst.info.layer_types.len {
		dst.info.layer_types[i] = ''
	}
	assert dst.info.layer_types == ['', '', '']

	for variable in dst.info.layers[1].variables() {
		for i in 0 .. variable.value.size() {
			variable.value.set_nth(i, 0.0)
		}
	}

	load_portable_weights(mut dst, os.join_path(dir, 'manifest.json'))!
	assert dst.info.layers[1].variables()[0].value.to_array() == [0.25, -0.5]
	assert dst.info.layers[1].variables()[1].value.to_array() == [0.1]
}

fn test_load_rejects_unconfined_entry_file() ! {
	dir := portable_test_dir()!
	defer {
		os.rmdir_all(dir) or {}
	}
	ctx := autograd.ctx[f64]()
	mut model := portable_test_model(ctx)
	export_portable_weights(model, dir)!

	outside := os.join_path(os.dir(dir), 'vtl_portable_weights_outside.npy')
	os.write_file(outside, 'not a valid npy file')!
	defer {
		os.rm(outside) or {}
	}
	for i, file in ['', '../vtl_portable_weights_outside.npy', outside] {
		mut manifest := read_portable_manifest(os.join_path(dir, 'manifest.json'))!
		first := manifest.weights[0]
		mut weights := []PortableWeight{cap: manifest.weights.len}
		weights << PortableWeight{
			name:  first.name
			file:  file
			dtype: first.dtype
			shape: first.shape
		}
		weights << manifest.weights[1..]
		manifest.weights = weights
		path := os.join_path(dir, 'unconfined_${i}.json')
		os.write_file(path, json2.encode(manifest))!

		load_portable_weights(mut model, path) or {
			assert err.msg().contains('confined') || err.msg().contains('entry file is empty'), 'unexpected error: ${err.msg()}'
			continue
		}
		assert false, 'unconfined manifest entry should be rejected: `${file}`'
	}
}

fn test_load_does_not_partially_restore_on_file_error() ! {
	dir := portable_test_dir()!
	defer {
		os.rmdir_all(dir) or {}
	}
	ctx := autograd.ctx[f64]()
	mut model := portable_test_model(ctx)
	export_portable_weights(model, dir)!
	// Make the second parameter file unreadable while the first stays valid.
	os.rm(os.join_path(dir, 'layer_1_param_1.npy'))!

	variables := model.info.layers[1].variables()
	for variable in variables {
		for i in 0 .. variable.value.size() {
			variable.value.set_nth(i, 0.0)
		}
	}

	load_portable_weights(mut model, os.join_path(dir, 'manifest.json')) or {
		assert variables[0].value.to_array() == [0.0, 0.0]
		assert variables[1].value.to_array() == [0.0]
		return
	}
	assert false, 'load with a missing parameter file should fail'
}
