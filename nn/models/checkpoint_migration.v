module models

import json2

// MigrationResult describes an upgraded checkpoint payload.
pub struct MigrationResult {
pub:
	from_version int
	to_version   int
	data         []u8
	applied      []string
}

// CheckpointMigrationFn transforms a decoded checkpoint root object and
// returns the upgraded root. Implementations must set the root `version`
// field to the migration's `to_version`; the registry rejects steps that do
// not advance the version.
pub type CheckpointMigrationFn = fn (map[string]json2.Any) !map[string]json2.Any

// CheckpointMigration is one validated schema-upgrade step in a migration
// registry. `name` is recorded in `MigrationResult.applied` when the step
// runs, so it should read as the transition it performs (for example
// `v0-to-v1`).
pub struct CheckpointMigration {
pub:
	from_version int
	to_version   int
	name         string
	apply        CheckpointMigrationFn = unsafe { nil }
}

// MapLocation is the supported checkpoint target. Device remapping is not
// available yet, so non-CPU locations must fail explicitly.
pub enum MapLocation {
	cpu
}

// parse_map_location accepts only `cpu` and rejects accelerator locations.
pub fn parse_map_location(text string) !MapLocation {
	if text == 'cpu' {
		return .cpu
	}
	return error('checkpoint: device remapping to ${text} is not supported; use cpu')
}

fn checkpoint_validate_migration(migration CheckpointMigration) ! {
	if migration.name == '' {
		return error('checkpoint: migration from version ${migration.from_version} has no name')
	}
	if migration.apply == unsafe { nil } {
		return error('checkpoint: migration ${migration.name} has no apply function')
	}
	if migration.from_version < 0 {
		return error('checkpoint: migration ${migration.name} has negative from_version ${migration.from_version}')
	}
	if migration.to_version <= migration.from_version {
		return error('checkpoint: migration ${migration.name} does not advance version ${migration.from_version} to ${migration.to_version}')
	}
}

// validate_checkpoint_migrations rejects registries that cannot be applied
// unambiguously: unnamed or functionless steps, negative or non-advancing
// version steps, and duplicate steps for the same source version.
pub fn validate_checkpoint_migrations(migrations []CheckpointMigration) ! {
	for i, migration in migrations {
		checkpoint_validate_migration(migration)!
		for j in i + 1 .. migrations.len {
			if migrations[j].from_version == migration.from_version {
				return error('checkpoint: duplicate migration from version ${migration.from_version} (${migration.name} and ${migrations[j].name})')
			}
		}
	}
}

// register_checkpoint_migration returns a new registry containing
// `migration`, or fails if the step itself is invalid or another step
// already starts at the same source version. The input registry is left
// unchanged.
pub fn register_checkpoint_migration(migrations []CheckpointMigration,
	migration CheckpointMigration) ![]CheckpointMigration {
	checkpoint_validate_migration(migration)!
	for existing in migrations {
		checkpoint_validate_migration(existing)!
		if existing.from_version == migration.from_version {
			return error('checkpoint: duplicate migration from version ${migration.from_version} (${existing.name} and ${migration.name})')
		}
	}
	mut upgraded := migrations.clone()
	upgraded << migration
	return upgraded
}

// default_checkpoint_migrations returns the migrations built into this
// version of the library: the single legacy v0-to-v1 step.
pub fn default_checkpoint_migrations() []CheckpointMigration {
	return [
		CheckpointMigration{
			from_version: 0
			to_version:   1
			name:         'v0-to-v1'
			apply:        checkpoint_migrate_v0_to_v1
		},
	]
}

fn checkpoint_migrate_v0_to_v1(root map[string]json2.Any) !map[string]json2.Any {
	mut upgraded_root := root.clone()
	if 'format' in upgraded_root {
		existing_format := inference_checkpoint_string(upgraded_root['format']!, 'format')!
		if existing_format != inference_checkpoint_format {
			return error('checkpoint: unsupported format ${existing_format}')
		}
	}
	upgraded_root['format'] = inference_checkpoint_format
	upgraded_root['version'] = inference_checkpoint_version
	layers := inference_checkpoint_array(inference_checkpoint_field(upgraded_root, 'layers', 'root')!,
		'layers')!
	for layer_value in layers {
		mut layer := inference_checkpoint_object(layer_value, 'layer')!
		parameters := inference_checkpoint_array(inference_checkpoint_field(layer,
			'parameters', 'layer')!, 'parameters')!
		mut upgraded := []json2.Any{}
		for parameter_value in parameters {
			mut parameter := inference_checkpoint_object(parameter_value, 'parameter')!
			if 'data' in parameter {
				if 'values' in parameter {
					return error('checkpoint: parameter has both data and values')
				}
				parameter['values'] = parameter['data']!
				parameter.delete('data')
			}
			upgraded << parameter
		}
		layer['parameters'] = upgraded
	}
	return upgraded_root
}

fn checkpoint_find_migration(migrations []CheckpointMigration, from_version int) !CheckpointMigration {
	mut found := []CheckpointMigration{}
	for migration in migrations {
		if migration.from_version == from_version {
			found << migration
		}
	}
	if found.len == 0 {
		return error('checkpoint: no migration from version ${from_version}')
	}
	if found.len > 1 {
		return error('checkpoint: duplicate migration from version ${from_version}')
	}
	return found[0]
}

// migrate_checkpoint_with_migrations upgrades a checkpoint payload to
// `target_version` by chaining registry steps in version order. Each step
// must advance the version and set the root `version` field to its
// `to_version`; gaps, duplicates, overshoots and non-advancing steps fail
// closed. When the target is the current schema version the migrated
// payload is additionally validated against that schema before returning.
pub fn migrate_checkpoint_with_migrations(data []u8, target_version int,
	migrations []CheckpointMigration) !MigrationResult {
	if target_version < 0 {
		return error('checkpoint: target version ${target_version} is not supported')
	}
	if data.len == 0 {
		return error('checkpoint: payload is empty')
	}
	validate_checkpoint_migrations(migrations)!
	decoded := json2.decode[json2.Any](data.bytestr()) or {
		return error('checkpoint: payload is not valid JSON')
	}
	mut root := inference_checkpoint_object(decoded, 'root')!

	mut from_version := 0
	if 'version' in root {
		from_version = inference_checkpoint_integer(root['version']!, 'version')!
	}
	if from_version < 0 {
		return error('checkpoint: version ${from_version} is negative')
	}
	if from_version > target_version {
		return error('checkpoint: version ${from_version} is newer than supported version ${target_version}')
	}

	mut applied := []string{}
	mut current_version := from_version
	for current_version < target_version {
		step := checkpoint_find_migration(migrations, current_version)!
		if step.to_version > target_version {
			return error('checkpoint: migration ${step.name} overshoots target version ${target_version}')
		}
		root = step.apply(root)!
		if 'version' !in root {
			return error('checkpoint: migration ${step.name} did not set version ${step.to_version}')
		}
		advanced_version := inference_checkpoint_integer(root['version']!, 'version')!
		if advanced_version != step.to_version {
			return error('checkpoint: migration ${step.name} did not advance version to ${step.to_version}')
		}
		current_version = step.to_version
		applied << step.name
	}

	encoded := json2.encode(root)
	if target_version == inference_checkpoint_version {
		inference_checkpoint_validate_json(encoded)!
	}
	return MigrationResult{
		from_version: from_version
		to_version:   target_version
		data:         encoded.bytes()
		applied:      applied
	}
}

// migrate_checkpoint upgrades a legacy inference checkpoint to the current
// schema using the default migration registry. Version 0 payloads omit
// `format`/`version` and use `data` for parameter values; they are upgraded
// to version 1 by renaming that field and adding the version metadata.
// Unknown or newer versions fail closed.
pub fn migrate_checkpoint(data []u8, target_version int) !MigrationResult {
	if target_version != inference_checkpoint_version {
		return error('checkpoint: target version ${target_version} is not supported')
	}
	return migrate_checkpoint_with_migrations(data, target_version, default_checkpoint_migrations())
}
