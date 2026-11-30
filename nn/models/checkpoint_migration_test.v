module models

import os
import vtl.autograd

const legacy_checkpoint = '{"model":"Sequential","dtype":"float64","layers":[' +
	'{"type_name":"InputLayer","config":{"shape_0":2},"output_shape":[2],"parameters":[]},' +
	'{"type_name":"LinearLayer","config":{"in_features":2,"out_features":1},"output_shape":[1],' +
	'"parameters":[{"name":"weight","shape":[1,2],"dtype":"float64","data":[0.25,-0.5]},' +
	'{"name":"bias","shape":[1,1],"dtype":"float64","data":[0.1]}]},' +
	'{"type_name":"ReLULayer","config":{},"output_shape":[1],"parameters":[]}]}'

fn migration_test_dir() !string {
	dir := os.join_path(os.temp_dir(), 'vtl_checkpoint_migration_${os.getpid()}')
	os.mkdir_all(dir)!
	return dir
}

fn migration_test_model(ctx &autograd.Context[f64]) &Sequential[f64] {
	mut model := sequential_from_ctx[f64](ctx)
	model.input([2])
	model.linear(1)
	model.relu()
	return model
}

fn test_migrates_legacy_checkpoint_and_loads() ! {
	result := migrate_checkpoint(legacy_checkpoint.bytes(), 1)!
	assert result.from_version == 0
	assert result.to_version == 1
	assert result.applied == ['v0-to-v1']

	dir := migration_test_dir()!
	defer {
		os.rmdir_all(dir) or {}
	}
	path := os.join_path(dir, 'migrated.json')
	os.write_file(path, result.data.bytestr())!

	mut model := migration_test_model(autograd.ctx[f64]())
	model.load_inference_checkpoint(path)!
	variables := model.info.layers[1].variables()
	assert variables[0].value.to_array() == [f64(0.25), -0.5]
	assert variables[1].value.to_array() == [f64(0.1)]
}

fn test_rejects_existing_v0_format_other_than_current() ! {
	for replacement in ['"format":"other"', '"format":123'] {
		payload := legacy_checkpoint.replace('"model":"Sequential"', '${replacement},"model":"Sequential"')
		migrate_checkpoint(payload.bytes(), 1) or {
			assert err.msg().contains('format'), 'unexpected error: ${err.msg()}'
			continue
		}
		assert false, 'v0 payload with an existing format must not be rewritten'
	}
}

fn test_loads_legacy_payload_from_memory_with_map_location() ! {
	location := parse_map_location('cpu')!
	mut model := migration_test_model(autograd.ctx[f64]())
	model.load_inference_checkpoint_bytes(legacy_checkpoint.bytes(), location)!
	variables := model.info.layers[1].variables()
	assert variables[0].value.to_array() == [f64(0.25), -0.5]
	assert variables[1].value.to_array() == [f64(0.1)]
}

fn test_load_inference_checkpoint_rejects_unsupported_location() ! {
	mut model := migration_test_model(autograd.ctx[f64]())
	model.load_inference_checkpoint_with_location('unused.json', 'cuda:0') or {
		assert err.msg().contains('not supported'), 'unexpected error: ${err.msg()}'
		return
	}
	assert false, 'accelerator location should be rejected'
}

fn test_rejects_newer_checkpoint_version() ! {
	mut newer := legacy_checkpoint
	newer = newer.replace('"model":"Sequential"', '"version":99,"model":"Sequential"')
	migrate_checkpoint(newer.bytes(), 1) or {
		assert err.msg().contains('newer than supported')
		return
	}
	assert false, 'newer version should be rejected'
}

fn test_rejects_unsupported_target_version() ! {
	migrate_checkpoint(legacy_checkpoint.bytes(), 2) or {
		assert err.msg().contains('target version')
		return
	}
	assert false, 'unsupported target should be rejected'
}

fn test_map_location_only_supports_cpu() ! {
	assert parse_map_location('cpu')! == .cpu
	parse_map_location('cuda:0') or {
		assert err.msg().contains('not supported')
		return
	}
	assert false, 'device remapping should be rejected'
}
