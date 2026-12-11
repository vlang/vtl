module models

import json2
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

fn migration_test_v1_to_v2(root map[string]json2.Any) !map[string]json2.Any {
	mut upgraded := root.clone()
	upgraded['version'] = 2
	upgraded['test_marker'] = 'v2'
	return upgraded
}

fn migration_test_v1_to_v2_wrong_version(root map[string]json2.Any) !map[string]json2.Any {
	mut upgraded := root.clone()
	upgraded['version'] = 1
	return upgraded
}

fn migration_test_v1_to_v2_missing_version(root map[string]json2.Any) !map[string]json2.Any {
	mut upgraded := root.clone()
	upgraded.delete('version')
	return upgraded
}

fn migration_test_v1_to_v2_step() CheckpointMigration {
	return CheckpointMigration{
		from_version: 1
		to_version:   2
		name:         'test-v1-to-v2'
		apply:        migration_test_v1_to_v2
	}
}

fn test_migration_registry_chains_multiple_versions() ! {
	default_migrations := default_checkpoint_migrations()
	assert default_migrations.len == 1
	assert default_migrations[0].name == 'v0-to-v1'

	migrations := register_checkpoint_migration(default_migrations, migration_test_v1_to_v2_step())!
	// Registration returns a new registry; the input is unchanged.
	assert default_migrations.len == 1
	assert migrations.len == 2

	result := migrate_checkpoint_with_migrations(legacy_checkpoint.bytes(), 2, migrations)!
	assert result.from_version == 0
	assert result.to_version == 2
	assert result.applied == ['v0-to-v1', 'test-v1-to-v2']

	decoded := inference_checkpoint_object(json2.decode[json2.Any](result.data.bytestr())!, 'root')!
	assert inference_checkpoint_integer(decoded['version']!, 'version')! == 2
	assert inference_checkpoint_string(decoded['test_marker']!, 'test_marker')! == 'v2'
	layers := inference_checkpoint_array(inference_checkpoint_field(decoded, 'layers', 'root')!, 'layers')!
	layer := inference_checkpoint_object(layers[1], 'layer')!
	parameters := inference_checkpoint_array(inference_checkpoint_field(layer, 'parameters', 'layer')!,
		'parameters')!
	parameter := inference_checkpoint_object(parameters[0], 'parameter')!
	assert 'values' in parameter
	assert 'data' !in parameter
}

fn test_migration_registry_current_version_applies_no_steps() ! {
	migrated := migrate_checkpoint(legacy_checkpoint.bytes(), 1)!
	result := migrate_checkpoint_with_migrations(migrated.data, 1, default_checkpoint_migrations())!
	assert result.from_version == 1
	assert result.to_version == 1
	assert result.applied.len == 0
}

fn test_migration_registry_rejects_gap() ! {
	migrations := [migration_test_v1_to_v2_step()]
	migrate_checkpoint_with_migrations(legacy_checkpoint.bytes(), 2, migrations) or {
		assert err.msg().contains('no migration from version 0'), 'unexpected error: ${err.msg()}'
		return
	}
	assert false, 'a registry without a v0 step should not migrate a v0 payload'
}

fn test_migration_registry_rejects_duplicate_registration() ! {
	register_checkpoint_migration(default_checkpoint_migrations(), default_checkpoint_migrations()[0]) or {
		assert err.msg().contains('duplicate'), 'unexpected error: ${err.msg()}'
		return
	}
	assert false, 'duplicate source versions should be rejected at registration'
}

fn test_migration_registry_rejects_non_advancing_step() ! {
	step := CheckpointMigration{
		from_version: 1
		to_version:   1
		name:         'test-v1-to-v1'
		apply:        migration_test_v1_to_v2
	}
	register_checkpoint_migration(default_checkpoint_migrations(), step) or {
		assert err.msg().contains('does not advance'), 'unexpected error: ${err.msg()}'
		return
	}
	assert false, 'non-advancing steps should be rejected at registration'
}

fn test_migration_registry_rejects_unnamed_and_functionless_steps() ! {
	missing_name := CheckpointMigration{
		from_version: 1
		to_version:   2
		apply:        migration_test_v1_to_v2
	}
	validate_checkpoint_migrations([missing_name]) or {
		assert err.msg().contains('no name'), 'unexpected error: ${err.msg()}'
		return
	}
	assert false, 'unnamed steps should be rejected'
}

fn test_migration_registry_rejects_step_without_apply_function() ! {
	missing_apply := CheckpointMigration{
		from_version: 1
		to_version:   2
		name:         'test-missing-apply'
	}
	validate_checkpoint_migrations([missing_apply]) or {
		assert err.msg().contains('no apply function'), 'unexpected error: ${err.msg()}'
		return
	}
	assert false, 'steps without an apply function should be rejected'
}

fn test_migration_registry_rejects_overshooting_step() ! {
	step := CheckpointMigration{
		from_version: 1
		to_version:   3
		name:         'test-v1-to-v3'
		apply:        migration_test_v1_to_v2
	}
	migrations := register_checkpoint_migration(default_checkpoint_migrations(), step)!
	migrate_checkpoint_with_migrations(legacy_checkpoint.bytes(), 2, migrations) or {
		assert err.msg().contains('overshoots'), 'unexpected error: ${err.msg()}'
		return
	}
	assert false, 'a step past the target version should be rejected'
}

fn test_migration_registry_rejects_step_that_does_not_advance_version_field() ! {
	step := CheckpointMigration{
		from_version: 1
		to_version:   2
		name:         'test-v1-to-v2-wrong-version'
		apply:        migration_test_v1_to_v2_wrong_version
	}
	migrations := register_checkpoint_migration(default_checkpoint_migrations(), step)!
	migrate_checkpoint_with_migrations(legacy_checkpoint.bytes(), 2, migrations) or {
		assert err.msg().contains('did not advance'), 'unexpected error: ${err.msg()}'
		return
	}
	assert false, 'a step leaving the version field behind should be rejected'
}

fn test_migration_registry_rejects_step_that_drops_version_field() ! {
	step := CheckpointMigration{
		from_version: 1
		to_version:   2
		name:         'test-v1-to-v2-missing-version'
		apply:        migration_test_v1_to_v2_missing_version
	}
	migrations := register_checkpoint_migration(default_checkpoint_migrations(), step)!
	migrate_checkpoint_with_migrations(legacy_checkpoint.bytes(), 2, migrations) or {
		assert err.msg().contains('did not set version'), 'unexpected error: ${err.msg()}'
		return
	}
	assert false, 'a step dropping the version field should be rejected'
}

fn test_migrate_checkpoint_is_idempotent_at_current_version() ! {
	migrated := migrate_checkpoint(legacy_checkpoint.bytes(), 1)!
	result := migrate_checkpoint(migrated.data, 1)!
	assert result.from_version == 1
	assert result.to_version == 1
	assert result.applied.len == 0
}

fn test_rejects_empty_and_malformed_payloads() ! {
	for payload in ['', '{', 'not json', '[]', '"text"', '42', 'null'] {
		migrate_checkpoint(payload.bytes(), 1) or {
			assert err.msg().len > 0, 'rejection must carry a diagnostic'
			continue
		}
		assert false, 'malformed payload must be rejected: ${payload}'
	}
}

fn test_rejects_negative_version() ! {
	payload := legacy_checkpoint.replace('"model":"Sequential"',
		'"version":-1,"model":"Sequential"')
	migrate_checkpoint(payload.bytes(), 1) or {
		assert err.msg().contains('negative'), 'unexpected error: ${err.msg()}'
		return
	}
	assert false, 'negative versions should be rejected'
}

fn test_rejects_fractional_and_string_versions() ! {
	for replacement in ['"version":1.5', '"version":"1"'] {
		payload := legacy_checkpoint.replace('"model":"Sequential"', '${replacement},"model":"Sequential"')
		migrate_checkpoint(payload.bytes(), 1) or {
			assert err.msg().contains('integer'), 'unexpected error: ${err.msg()}'
			continue
		}
		assert false, 'non-integer versions should be rejected: ${replacement}'
	}
}

fn test_rejects_parameter_with_both_data_and_values() ! {
	payload := legacy_checkpoint.replace('"data":[0.25,-0.5]',
		'"data":[0.25,-0.5],"values":[0.25,-0.5]')
	migrate_checkpoint(payload.bytes(), 1) or {
		assert err.msg().contains('both data and values'), 'unexpected error: ${err.msg()}'
		return
	}
	assert false, 'parameters with both data and values should be rejected'
}

fn test_rejects_malformed_v0_layer_shapes() ! {
	payloads := [
		'{"model":"Sequential","dtype":"float64"}',
		'{"model":"Sequential","dtype":"float64","layers":[42]}',
		'{"model":"Sequential","dtype":"float64","layers":[{"type_name":"LinearLayer"}]}',
		'{"model":"Sequential","dtype":"float64","layers":[{"type_name":"LinearLayer","parameters":[42]}]}',
		'{"model":"Sequential","dtype":"float64","layers":[{"type_name":"LinearLayer","parameters":{}}]}',
	]
	for payload in payloads {
		migrate_checkpoint(payload.bytes(), 1) or {
			assert err.msg().len > 0, 'rejection must carry a diagnostic'
			continue
		}
		assert false, 'malformed v0 payload must be rejected: ${payload}'
	}
}

fn test_rejects_current_payload_with_wrong_format() ! {
	migrated := migrate_checkpoint(legacy_checkpoint.bytes(), 1)!
	mut root := inference_checkpoint_object(json2.decode[json2.Any](migrated.data.bytestr())!, 'root')!
	root['format'] = 'other.format'
	payload := json2.encode(root)
	migrate_checkpoint(payload.bytes(), 1) or {
		assert err.msg().contains('format'), 'unexpected error: ${err.msg()}'
		return
	}
	assert false, 'a v1 payload with a foreign format should be rejected'
}

fn test_rejects_current_payload_with_unknown_root_field() ! {
	migrated := migrate_checkpoint(legacy_checkpoint.bytes(), 1)!
	mut root := inference_checkpoint_object(json2.decode[json2.Any](migrated.data.bytestr())!, 'root')!
	root['unexpected'] = 'x'
	payload := json2.encode(root)
	migrate_checkpoint(payload.bytes(), 1) or {
		assert err.msg().contains('invalid fields'), 'unexpected error: ${err.msg()}'
		return
	}
	assert false, 'a v1 payload with unknown fields should be rejected'
}
