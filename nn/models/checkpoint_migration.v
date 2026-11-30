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

// migrate_checkpoint upgrades a legacy inference checkpoint to the current
// schema. Version 0 payloads omit `format`/`version` and use `data` for
// parameter values; they are upgraded to version 1 by renaming that field and
// adding the version metadata. Unknown or newer versions fail closed.
pub fn migrate_checkpoint(data []u8, target_version int) !MigrationResult {
	if target_version != inference_checkpoint_version {
		return error('checkpoint: target version ${target_version} is not supported')
	}
	if data.len == 0 {
		return error('checkpoint: payload is empty')
	}
	decoded := json2.decode[json2.Any](data.bytestr()) or {
		return error('checkpoint: payload is not valid JSON')
	}
	mut root := inference_checkpoint_object(decoded, 'root')!

	mut from_version := 0
	if 'version' in root {
		from_version = inference_checkpoint_integer(root['version']!, 'version')!
	}
	if from_version > target_version {
		return error('checkpoint: version ${from_version} is newer than supported version ${target_version}')
	}
	mut applied := []string{}
	if from_version == 0 {
		if 'format' in root {
			existing_format := inference_checkpoint_string(root['format']!, 'format')!
			if existing_format != inference_checkpoint_format {
				return error('checkpoint: unsupported format ${existing_format}')
			}
		}
		root['format'] = inference_checkpoint_format
		root['version'] = inference_checkpoint_version
		layers := inference_checkpoint_array(inference_checkpoint_field(root, 'layers', 'root')!,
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
		applied << 'v0-to-v1'
	} else if from_version < target_version {
		return error('checkpoint: no migration from version ${from_version}')
	}

	encoded := json2.encode(root)
	inference_checkpoint_validate_json(encoded)!
	return MigrationResult{
		from_version: from_version
		to_version:   target_version
		data:         encoded.bytes()
		applied:      applied
	}
}
