module inference

import encoding.binary
import math
import os

// gguf_magic is the 4-byte ASCII prefix (`GGUF`) of GGUF model files.
pub const gguf_magic = 'GGUF'

// gguf_max_header_bytes bounds header metadata reads to 64 MiB to protect host memory.
pub const gguf_max_header_bytes = 64 * 1024 * 1024

// gguf_max_metadata_entries bounds the maximum number of metadata KV pairs or tensors accepted.
pub const gguf_max_metadata_entries = u64(16384)

// gguf_max_array_items bounds the maximum number of elements in a GGUF metadata array (e.g. tokenizer vocab).
pub const gguf_max_array_items = u64(524288)

// GgufTensorType enumerates standard GGML tensor storage formats found in GGUF v2/v3 headers.
pub enum GgufTensorType {
	f32     = 0
	f16     = 1
	q4_0    = 2
	q4_1    = 3
	q5_0    = 6
	q5_1    = 7
	q8_0    = 8
	q8_1    = 9
	q2_k    = 10
	q3_k    = 11
	q4_k    = 12
	q5_k    = 13
	q6_k    = 14
	q8_k    = 15
	iq2_xxs = 16
	bf16    = 30
}

// block_elements returns the number of scalar weights encoded per storage block for `t`.
pub fn (t GgufTensorType) block_elements() int {
	return match t {
		.f32, .f16, .bf16 { 1 }
		.q4_0, .q4_1, .q5_0, .q5_1, .q8_0, .q8_1 { 32 }
		.q2_k, .q3_k, .q4_k, .q5_k, .q6_k, .q8_k, .iq2_xxs { 256 }
	}
}

// block_bytes returns the byte size of one storage block for `t`.
pub fn (t GgufTensorType) block_bytes() int {
	return match t {
		.f32 { 4 }
		.f16, .bf16 { 2 }
		.q4_0 { 18 }
		.q4_1 { 20 }
		.q5_0 { 22 }
		.q5_1 { 24 }
		.q8_0 { 34 }
		.q8_1 { 36 }
		.q2_k { 84 }
		.q3_k { 110 }
		.q4_k { 144 }
		.q5_k { 176 }
		.q6_k { 210 }
		.q8_k { 292 }
		.iq2_xxs { 66 }
	}
}

// is_quantized reports whether `t` uses block quantization (`block_elements() > 1`).
pub fn (t GgufTensorType) is_quantized() bool {
	return t.block_elements() > 1
}

// GgufSkippedArray records metadata array type and item count when an array is not materialized into memory.
pub struct GgufSkippedArray {
pub:
	elem_type u32
	len       u64
}

// GgufValue represents a typed GGUF metadata value decoded from a file header.
pub type GgufValue = GgufSkippedArray
	| []bool
	| []f32
	| []i32
	| []string
	| []u32
	| bool
	| f32
	| f64
	| i16
	| i32
	| i64
	| i8
	| string
	| u16
	| u32
	| u64
	| u8

// GgufTensorDescriptor describes one tensor's shape, GGML storage type, element count, and byte span in a GGUF file.
pub struct GgufTensorDescriptor {
pub:
	name         string
	dims         []u64
	dtype        GgufTensorType
	offset       u64
	num_elements u64
	byte_size    u64
}

// GgufMetadata stores parsed GGUF v2/v3 header fields, metadata key-values, alignment, and validated tensor descriptors.
pub struct GgufMetadata {
pub:
	version      u32
	alignment    u32
	data_offset  u64
	file_size    u64
	kv           map[string]GgufValue
	tensors      map[string]GgufTensorDescriptor
	tensor_order []string
}

struct GgufReader {
	buf []u8
mut:
	pos int
}

fn (mut r GgufReader) read_bytes(n u64) ![]u8 {
	if r.pos < 0 || n > u64(r.buf.len - r.pos) {
		return error('vtl.nn.inference: truncated GGUF header at byte ${r.pos} (need ${n} bytes)')
	}
	start := r.pos
	r.pos += int(n)
	return r.buf[start..r.pos]
}

fn (mut r GgufReader) read_u8() !u8 {
	return r.read_bytes(1)![0]
}

fn (mut r GgufReader) read_u16() !u16 {
	return binary.little_endian_u16(r.read_bytes(2)!)
}

fn (mut r GgufReader) read_u32() !u32 {
	return binary.little_endian_u32(r.read_bytes(4)!)
}

fn (mut r GgufReader) read_u64() !u64 {
	return binary.little_endian_u64(r.read_bytes(8)!)
}

fn (mut r GgufReader) read_string() !string {
	n := r.read_u64()!
	if n > u64(gguf_max_header_bytes) {
		return error('vtl.nn.inference: GGUF string length ${n} exceeds bounded limit')
	}
	return r.read_bytes(n)!.bytestr()
}

fn gguf_scalar_width(kind u32) !u64 {
	return match kind {
		0, 1, 7 { u64(1) }
		2, 3 { u64(2) }
		4, 5, 6 { u64(4) }
		10, 11, 12 { u64(8) }
		else { error('vtl.nn.inference: unsupported GGUF metadata type id ${kind}') }
	}
}

fn (mut r GgufReader) read_metadata_value(key string) !GgufValue {
	kind := r.read_u32()!
	return match kind {
		0 { GgufValue(r.read_u8()!) }
		1 { GgufValue(i8(r.read_u8()!)) }
		2 { GgufValue(r.read_u16()!) }
		3 { GgufValue(i16(r.read_u16()!)) }
		4 { GgufValue(r.read_u32()!) }
		5 { GgufValue(i32(r.read_u32()!)) }
		6 { GgufValue(math.f32_from_bits(r.read_u32()!)) }
		7 { GgufValue(r.read_u8()! != 0) }
		8 { GgufValue(r.read_string()!) }
		10 { GgufValue(r.read_u64()!) }
		11 { GgufValue(i64(r.read_u64()!)) }
		12 { GgufValue(math.f64_from_bits(r.read_u64()!)) }
		9 {
			elem_type := r.read_u32()!
			count := r.read_u64()!
			if count > gguf_max_array_items {
				return error('vtl.nn.inference: GGUF array "${key}" count ${count} exceeds limit ${gguf_max_array_items}')
			}
			elem_width := if elem_type == 8 { u64(8) } else { gguf_scalar_width(elem_type)! }
			if count > u64(r.buf.len - r.pos) / elem_width {
				return error('vtl.nn.inference: truncated GGUF array "${key}"')
			}
			if elem_type == 8 {
				if count <= 262144 {
					mut arr := []string{cap: int(count)}
					for _ in 0 .. int(count) {
						arr << r.read_string()!
					}
					return GgufValue(arr)
				}
				for _ in 0 .. int(count) {
					_ := r.read_string()!
				}
				return GgufValue(GgufSkippedArray{
					elem_type: elem_type
					len:       count
				})
			}
			match elem_type {
				4 {
					mut arr := []u32{len: int(count)}
					for i in 0 .. int(count) {
						arr[i] = r.read_u32()!
					}
					return GgufValue(arr)
				}
				5 {
					mut arr := []i32{len: int(count)}
					for i in 0 .. int(count) {
						arr[i] = i32(r.read_u32()!)
					}
					return GgufValue(arr)
				}
				6 {
					mut arr := []f32{len: int(count)}
					for i in 0 .. int(count) {
						arr[i] = math.f32_from_bits(r.read_u32()!)
					}
					return GgufValue(arr)
				}
				7 {
					mut arr := []bool{len: int(count)}
					for i in 0 .. int(count) {
						arr[i] = r.read_u8()! != 0
					}
					return GgufValue(arr)
				}
				else {
					r.read_bytes(count * elem_width)!
					return GgufValue(GgufSkippedArray{
						elem_type: elem_type
						len:       count
					})
				}
			}
		}
		else {
			return error('vtl.nn.inference: unsupported GGUF metadata type id ${kind} for "${key}"')
		}
	}
}

fn ggml_type_from_id(id u32, name string) !GgufTensorType {
	return match id {
		0 { GgufTensorType.f32 }
		1 { GgufTensorType.f16 }
		2 { GgufTensorType.q4_0 }
		3 { GgufTensorType.q4_1 }
		6 { GgufTensorType.q5_0 }
		7 { GgufTensorType.q5_1 }
		8 { GgufTensorType.q8_0 }
		9 { GgufTensorType.q8_1 }
		10 { GgufTensorType.q2_k }
		11 { GgufTensorType.q3_k }
		12 { GgufTensorType.q4_k }
		13 { GgufTensorType.q5_k }
		14 { GgufTensorType.q6_k }
		15 { GgufTensorType.q8_k }
		16 { GgufTensorType.iq2_xxs }
		30 { GgufTensorType.bf16 }
		else { return error('vtl.nn.inference: unsupported GGML tensor type ${id} for "${name}"') }
	}
}

// parse_gguf_bytes parses a little-endian GGUF v2/v3 header buffer and validates tensor spans against `total_file_size`.
pub fn parse_gguf_bytes(bytes []u8, total_file_size u64) !GgufMetadata {
	if bytes.len < 24 {
		return error('vtl.nn.inference: buffer too short (${bytes.len} bytes) for GGUF header')
	}
	mut r := GgufReader{
		buf: bytes
	}
	if r.read_bytes(4)!.bytestr() != gguf_magic {
		return error('vtl.nn.inference: invalid GGUF magic header')
	}
	version := r.read_u32()!
	if version != 2 && version != 3 {
		return error('vtl.nn.inference: expected little-endian GGUF v2 or v3, got version ${version}')
	}
	tensor_count := r.read_u64()!
	meta_count := r.read_u64()!
	if tensor_count > gguf_max_metadata_entries || meta_count > gguf_max_metadata_entries {
		return error('vtl.nn.inference: GGUF entry count (tensors=${tensor_count}, kv=${meta_count}) exceeds limit ${gguf_max_metadata_entries}')
	}
	mut kv := map[string]GgufValue{}
	for _ in 0 .. int(meta_count) {
		key := r.read_string()!
		if key in kv {
			return error('vtl.nn.inference: duplicate GGUF metadata key "${key}"')
		}
		kv[key] = r.read_metadata_value(key)!
	}
	mut alignment := u32(32)
	if align_val := kv['general.alignment'] {
		if align_val is u32 {
			alignment = align_val
		} else {
			return error('vtl.nn.inference: general.alignment must be u32')
		}
	}
	if alignment < 8 || alignment > 1048576 || (alignment & (alignment - 1)) != 0 {
		return error('vtl.nn.inference: invalid GGUF alignment ${alignment}')
	}

	mut tensors := map[string]GgufTensorDescriptor{}
	mut tensor_order := []string{cap: int(tensor_count)}
	for _ in 0 .. int(tensor_count) {
		name := r.read_string()!
		if name in tensors {
			return error('vtl.nn.inference: duplicate GGUF tensor "${name}"')
		}
		n_dims := r.read_u32()!
		if n_dims == 0 || n_dims > 4 {
			return error('vtl.nn.inference: invalid rank ${n_dims} for GGUF tensor "${name}"')
		}
		mut dims := []u64{cap: int(n_dims)}
		mut num_elems := u64(1)
		for _ in 0 .. int(n_dims) {
			d := r.read_u64()!
			if d == 0 || d > u64(max_i64) / num_elems {
				return error('vtl.nn.inference: invalid or overflowing dimension ${d} for "${name}"')
			}
			num_elems *= d
			dims << d
		}
		dtype := ggml_type_from_id(r.read_u32()!, name)!
		offset := r.read_u64()!
		if offset % u64(alignment) != 0 {
			return error('vtl.nn.inference: tensor "${name}" offset ${offset} is not aligned to ${alignment}')
		}
		blk_elems := u64(dtype.block_elements())
		if dims[0] % blk_elems != 0 {
			return error('vtl.nn.inference: tensor "${name}" inner dimension ${dims[0]} not divisible by block size ${blk_elems}')
		}
		num_blocks := num_elems / blk_elems
		blk_bytes := u64(dtype.block_bytes())
		if num_blocks > u64(max_i64) / blk_bytes {
			return error('vtl.nn.inference: tensor "${name}" byte size overflows i64')
		}
		byte_size := num_blocks * blk_bytes
		tensors[name] = GgufTensorDescriptor{
			name:         name
			dims:         dims
			dtype:        dtype
			offset:       offset
			num_elements: num_elems
			byte_size:    byte_size
		}
		tensor_order << name
	}

	align64 := u64(alignment)
	data_offset := ((u64(r.pos) + align64 - 1) / align64) * align64
	if data_offset > total_file_size {
		return error('vtl.nn.inference: GGUF tensor data_offset ${data_offset} exceeds file size ${total_file_size}')
	}
	bytes_available := total_file_size - data_offset
	for name in tensor_order {
		desc := tensors[name]
		if desc.offset > bytes_available || desc.byte_size > bytes_available - desc.offset {
			return error('vtl.nn.inference: GGUF tensor "${name}" span [${desc.offset}, +${desc.byte_size}] exceeds available data ${bytes_available}')
		}
	}

	return GgufMetadata{
		version:      version
		alignment:    alignment
		data_offset:  data_offset
		file_size:    total_file_size
		kv:           kv
		tensors:      tensors
		tensor_order: tensor_order
	}
}

// read_gguf_metadata safely opens regular file `path`, reads at most `gguf_max_header_bytes`, and parses GGUF metadata.
pub fn read_gguf_metadata(path string) !GgufMetadata {
	if path.len == 0 {
		return error('vtl.nn.inference: GGUF path must not be empty')
	}
	st := os.lstat(path) or {
		return error('vtl.nn.inference: cannot stat GGUF file "${path}": ${err}')
	}
	if st.get_filetype() != .regular {
		return error('vtl.nn.inference: GGUF path "${path}" must be a regular file')
	}
	if st.size < 24 {
		return error('vtl.nn.inference: GGUF file "${path}" is too small (${st.size} bytes)')
	}
	total_size := u64(st.size)
	read_len := if st.size < gguf_max_header_bytes { int(st.size) } else { gguf_max_header_bytes }
	mut f := os.open(path) or {
		return error('vtl.nn.inference: failed to open "${path}": ${err}')
	}
	defer {
		f.close()
	}
	mut buf := []u8{len: read_len}
	n_read := f.read(mut buf) or {
		return error('vtl.nn.inference: failed to read header from "${path}": ${err}')
	}
	return parse_gguf_bytes(buf[..n_read], total_size)
}

// get_string returns a required string metadata entry for `key`.
pub fn (m GgufMetadata) get_string(key string) !string {
	val := m.kv[key] or { return error('vtl.nn.inference: missing GGUF metadata key "${key}"') }
	if val is string {
		return val
	}
	return error('vtl.nn.inference: GGUF key "${key}" is not a string')
}

// get_u32 returns a required u32 metadata entry for `key`.
pub fn (m GgufMetadata) get_u32(key string) !u32 {
	val := m.kv[key] or { return error('vtl.nn.inference: missing GGUF metadata key "${key}"') }
	if val is u32 {
		return val
	}
	return error('vtl.nn.inference: GGUF key "${key}" is not a u32')
}

// get_f32 returns a required f32 metadata entry for `key`.
pub fn (m GgufMetadata) get_f32(key string) !f32 {
	val := m.kv[key] or { return error('vtl.nn.inference: missing GGUF metadata key "${key}"') }
	if val is f32 {
		return val
	}
	return error('vtl.nn.inference: GGUF key "${key}" is not an f32')
}

// optional_u32 returns the u32 value for `key`, or `fallback` if absent.
pub fn (m GgufMetadata) optional_u32(key string, fallback u32) !u32 {
	if key in m.kv {
		return m.get_u32(key)!
	}
	return fallback
}

// tensor_descriptor returns the validated `GgufTensorDescriptor` for `name`.
pub fn (m GgufMetadata) tensor_descriptor(name string) !GgufTensorDescriptor {
	return m.tensors[name] or {
		return error('vtl.nn.inference: missing GGUF tensor "${name}"')
	}
}

// total_tensor_bytes returns the sum of declared byte sizes across all tensors in `m`.
pub fn (m GgufMetadata) total_tensor_bytes() u64 {
	mut total := u64(0)
	for name in m.tensor_order {
		total += m.tensors[name].byte_size
	}
	return total
}
