module models

import json2
import os
import vtl
import vtl.autograd
import vtl.npy

const portable_weights_format = 'vtl-portable-weights'

const portable_weights_version = '1.0'

// PortableWeight describes one exported parameter file.
pub struct PortableWeight {
pub:
	name  string
	file  string
	dtype string
pub mut:
	shape []int
}

// PortableManifest is the data-only manifest for a directory of `.npy`
// parameter files. It is intentionally independent of the VTL checkpoint
// format so Python/NumPy tooling can reconstruct the same weights.
pub struct PortableManifest {
pub:
	format      string = portable_weights_format
	model       string = 'Sequential'
	dtype       string
	layer_types []string
pub mut:
	version string = portable_weights_version
	weights []PortableWeight
}

fn portable_dtype[T]() !string {
	$if T is f64 {
		return 'f64'
	} $else $if T is f32 {
		return 'f32'
	} $else {
		return error('portable weights: only f32 and f64 models are supported')
	}
}

// export_portable_weights writes every Sequential parameter as a `.npy` file
// plus a JSON manifest. Paths inside the manifest are relative to `directory`.
// Only trainable parameters reported by `layer.variables()` are exported;
// non-trainable buffers such as BatchNorm running statistics are not included.
pub fn export_portable_weights[T](nn &Sequential[T], directory string) !PortableManifest {
	dtype := portable_dtype[T]()!
	os.mkdir_all(directory)!
	manifest_path := os.join_path(directory, 'manifest.json')
	if os.exists(manifest_path) {
		return error('portable weights: directory already contains a bundle')
	}
	mut layer_types := []string{cap: nn.info.layers.len}
	mut weights := []PortableWeight{}
	for i, layer in nn.info.layers {
		layer_type := if i < nn.info.layer_types.len { nn.info.layer_types[i] } else { '' }
		layer_types << layer_type
		for j, variable in layer.variables() {
			name := 'layer_${i}_param_${j}'
			file := '${name}.npy'
			npy.write(os.join_path(directory, file), variable.value)!
			weights << PortableWeight{
				name:  name
				file:  file
				shape: variable.value.shape.clone()
				dtype: dtype
			}
		}
	}
	manifest := PortableManifest{
		dtype:       dtype
		layer_types: layer_types
		weights:     weights
	}
	os.write_file(manifest_path, json2.encode(manifest))!
	return manifest
}

// portable_entry_path resolves a manifest entry relative to the bundle
// directory. Empty, absolute, and parent-traversing entries are rejected so a
// manifest cannot make the loader read files outside its own bundle.
fn portable_entry_path(directory string, file string) !string {
	if file.len == 0 {
		return error('portable weights: manifest entry file is empty')
	}
	if os.is_abs_path(file) {
		return error('portable weights: manifest entry file is not confined to the bundle: ${file}')
	}
	for part in file.replace('\\', '/').split('/') {
		if part == '..' {
			return error('portable weights: manifest entry file is not confined to the bundle: ${file}')
		}
	}
	return os.join_path(directory, file)
}

// read_portable_manifest validates a portable weights manifest before any
// file is read.
pub fn read_portable_manifest(path string) !PortableManifest {
	data := os.read_file(path)!
	manifest := json2.decode[PortableManifest](data)!
	if manifest.format != portable_weights_format || manifest.version != portable_weights_version {
		return error('portable weights: unsupported format or version')
	}
	if manifest.model != 'Sequential' {
		return error('portable weights: unsupported model ${manifest.model}')
	}
	if manifest.dtype !in ['f32', 'f64'] {
		return error('portable weights: unsupported dtype ${manifest.dtype}')
	}
	return manifest
}

// load_portable_weights restores parameters into an already-constructed
// Sequential model. Architecture, dtype, file count, entry path confinement,
// and each shape are validated before values are copied.
pub fn load_portable_weights[T](mut nn Sequential[T], manifest_path string) ! {
	expected_dtype := portable_dtype[T]()!
	manifest := read_portable_manifest(manifest_path)!
	if manifest.dtype != expected_dtype {
		return error('portable weights: dtype mismatch, expected ${expected_dtype}, got ${manifest.dtype}')
	}
	if manifest.layer_types.len != nn.info.layers.len {
		return error('portable weights: layer count mismatch')
	}
	for i, layer_type in manifest.layer_types {
		if i < nn.info.layer_types.len && layer_type != '' && nn.info.layer_types[i] != '' && layer_type != nn.info.layer_types[i] {
			return error('portable weights: layer type mismatch at index ${i}')
		}
	}

	mut variable_count := 0
	for layer in nn.info.layers {
		variable_count += layer.variables().len
	}
	if manifest.weights.len != variable_count {
		return error('portable weights: parameter count mismatch')
	}

	directory := os.dir(manifest_path)
	// Read and validate every parameter tensor before touching a live weight.
	// A failure on a later file must not leave the model partly restored.
	mut destinations := []&autograd.Variable[T]{}
	mut tensors := []&vtl.Tensor[T]{}
	mut index := 0
	for layer in nn.info.layers {
		for variable in layer.variables() {
			entry := manifest.weights[index]
			index++
			if entry.shape != variable.value.shape {
				return error('portable weights: shape mismatch for ${entry.name}')
			}
			if entry.dtype != expected_dtype {
				return error('portable weights: dtype mismatch for ${entry.name}')
			}
			tensor := npy.read[T](portable_entry_path(directory, entry.file)!)!
			if tensor.shape != variable.value.shape {
				return error('portable weights: file shape mismatch for ${entry.name}')
			}
			destinations << variable
			tensors << tensor
		}
	}
	for i, variable in destinations {
		tensor := tensors[i]
		for position in 0 .. variable.value.size() {
			variable.value.set_nth(position, tensor.get_nth[T](position))
		}
	}
}
