module models

import encoding.binary
import json2
import math
import os
import strings
import vtl

const safetensors_max_header_bytes = u64(100 * 1024 * 1024)

// SafetensorsTensorInfo describes a single tensor entry inside a Safetensors header.
pub struct SafetensorsTensorInfo {
pub:
	name         string
	dtype        string
	shape        []int
	data_offsets []u64
}

// SafetensorsHeader describes the parsed metadata and tensor table of a Safetensors payload.
pub struct SafetensorsHeader {
pub:
	header_len  u64
	data_offset u64
	metadata    map[string]string
	tensors     map[string]SafetensorsTensorInfo
}

// SafetensorsSaveOptions configures optional header metadata when writing Safetensors files.
@[params]
pub struct SafetensorsSaveOptions {
pub:
	metadata map[string]string
}

struct SafetensorsOffsetEntry {
	name  string
	begin u64
	end   u64
}

// inspect_safetensors_header reads and validates the 8-byte header length and JSON
// metadata header from a Safetensors file without loading tensor data payloads.
pub fn inspect_safetensors_header(path string) !SafetensorsHeader {
	validate_safetensors_file_path(path)!
	file_size := os.file_size(path)
	if file_size < 8 {
		return error('safetensors: file is truncated (fewer than 8 bytes)')
	}
	mut f := os.open(path)!
	defer {
		f.close()
	}
	len_bytes := f.read_bytes_at(8, 0)
	if len_bytes.len != 8 {
		return error('safetensors: failed to read 8-byte header length')
	}
	header_len := binary.little_endian_u64(len_bytes)
	validate_safetensors_header_bounds(header_len, u64(file_size))!
	header_bytes := f.read_bytes_at(int(header_len), 8)
	if u64(header_bytes.len) != header_len {
		return error('safetensors: truncated JSON header')
	}
	data_section_len := u64(file_size) - 8 - header_len
	return parse_safetensors_header(header_bytes.bytestr(), header_len, data_section_len)
}

// inspect_safetensors_header_bytes parses and validates a Safetensors header from
// an in-memory byte slice.
pub fn inspect_safetensors_header_bytes(bytes []u8) !SafetensorsHeader {
	if bytes.len < 8 {
		return error('safetensors: payload is truncated (fewer than 8 bytes)')
	}
	header_len := binary.little_endian_u64(bytes[..8])
	validate_safetensors_header_bounds(header_len, u64(bytes.len))!
	header_end := 8 + int(header_len)
	data_section_len := u64(bytes.len) - 8 - header_len
	return parse_safetensors_header(bytes[8..header_end].bytestr(), header_len, data_section_len)
}

// save_safetensors serializes a map of homogeneous CPU tensors into Hugging Face
// Safetensors binary format at `path`.
pub fn save_safetensors[T](path string, tensors map[string]&vtl.Tensor[T], options SafetensorsSaveOptions) ! {
	validate_safetensors_file_path(path)!
	payload := encode_safetensors[T](tensors, options)!
	os.write_file_array(path, payload)!
}

// encode_safetensors encodes a map of homogeneous CPU tensors into Hugging Face
// Safetensors bytes (`8-byte LE header_len` + JSON header + LE tensor payloads).
pub fn encode_safetensors[T](tensors map[string]&vtl.Tensor[T], options SafetensorsSaveOptions) ![]u8 {
	dtype := safetensors_dtype_for_type[T]()!
	elem_size := safetensors_dtype_width(dtype)!
	mut names := []string{cap: tensors.len}
	for name, _ in tensors {
		validate_safetensors_tensor_name(name)!
		names << name
	}
	names.sort()

	mut offsets := []u64{cap: names.len * 2}
	mut current_offset := u64(0)
	for name in names {
		tensor := tensors[name] or { return error('safetensors: missing tensor ${name}') }
		numel := safetensors_shape_numel(tensor.shape)!
		if elem_size > 0 && numel > max_u64 / u64(elem_size) {
			return error('safetensors: tensor ${name} byte length overflows u64')
		}
		byte_len := numel * u64(elem_size)
		if current_offset > max_u64 - byte_len {
			return error('safetensors: total payload length overflows u64')
		}
		offsets << current_offset
		current_offset += byte_len
		offsets << current_offset
	}
	if current_offset > u64(max_int) {
		return error('safetensors: total payload exceeds addressable slice size')
	}

	header_json := build_safetensors_header_json(names, tensors, offsets, dtype, options.metadata)
	header_bytes := header_json.bytes()
	header_len := u64(header_bytes.len)
	if header_len > safetensors_max_header_bytes {
		return error('safetensors: encoded header exceeds ${safetensors_max_header_bytes} bytes')
	}
	total_len_u64 := u64(8) + header_len + current_offset
	if total_len_u64 > u64(max_int) {
		return error('safetensors: total encoded size exceeds addressable memory')
	}

	mut out := []u8{len: int(total_len_u64)}
	binary.little_endian_put_u64(mut out[..8], header_len)
	if header_bytes.len > 0 {
		unsafe {
			vmemcpy(&out[8], &header_bytes[0], header_bytes.len)
		}
	}
	data_base := 8 + header_bytes.len
	for idx, name in names {
		tensor := tensors[name] or { continue }
		begin := int(offsets[idx * 2])
		end := int(offsets[idx * 2 + 1])
		if end > begin {
			write_safetensors_tensor_bytes[T](tensor, mut out[data_base + begin..data_base + end])!
		}
	}
	return out
}

// load_safetensors reads and validates a Safetensors file from `path`, returning
// all tensors decoded as `Tensor[T]`. When `T` is `f32`, `F32`, `F16`, and `BF16`
// payloads are safely decoded to `f32`.
pub fn load_safetensors[T](path string) !map[string]&vtl.Tensor[T] {
	validate_safetensors_file_path(path)!
	bytes := os.read_bytes(path)!
	return decode_safetensors[T](bytes)
}

// decode_safetensors decodes and validates an in-memory Safetensors payload into
// a map of `Tensor[T]`. When `T` is `f32`, `F32`, `F16`, and `BF16` payloads are
// safely decoded to `f32`.
pub fn decode_safetensors[T](bytes []u8) !map[string]&vtl.Tensor[T] {
	header := inspect_safetensors_header_bytes(bytes)!
	mut result := map[string]&vtl.Tensor[T]{}
	for name, info in header.tensors {
		result[name] = decode_safetensors_entry[T](bytes, header.data_offset, info)!
	}
	return result
}

// load_safetensors_tensor loads a single named tensor as `Tensor[T]` from a
// Safetensors file (useful for files containing mixed dtypes).
pub fn load_safetensors_tensor[T](path string, name string) !&vtl.Tensor[T] {
	validate_safetensors_file_path(path)!
	validate_safetensors_tensor_name(name)!
	bytes := os.read_bytes(path)!
	return decode_safetensors_tensor[T](bytes, name)
}

// decode_safetensors_tensor decodes a single named tensor as `Tensor[T]` from
// an in-memory Safetensors payload.
pub fn decode_safetensors_tensor[T](bytes []u8, name string) !&vtl.Tensor[T] {
	validate_safetensors_tensor_name(name)!
	header := inspect_safetensors_header_bytes(bytes)!
	info := header.tensors[name] or {
		return error('safetensors: tensor "${name}" not found in header')
	}
	return decode_safetensors_entry[T](bytes, header.data_offset, info)
}

fn validate_safetensors_file_path(path string) ! {
	if path.len == 0 {
		return error('safetensors: file path must not be empty')
	}
	if path.contains('\0') {
		return error('safetensors: file path contains NUL byte')
	}
	for part in path.replace('\\', '/').split('/') {
		if part == '..' {
			return error('safetensors: path traversal is not allowed in file path: ${path}')
		}
	}
}

fn validate_safetensors_tensor_name(name string) ! {
	if name.len == 0 || name == '__metadata__' {
		return error('safetensors: invalid tensor name "${name}"')
	}
	if name.contains('\0') {
		return error('safetensors: tensor name contains NUL byte')
	}
	if os.is_abs_path(name) || name.starts_with('/') || name.starts_with('\\') {
		return error('safetensors: path-like absolute tensor name is not allowed: ${name}')
	}
	for part in name.replace('\\', '/').split('/') {
		if part == '..' {
			return error('safetensors: path traversal is not allowed in tensor name: ${name}')
		}
	}
}

fn validate_safetensors_header_bounds(header_len u64, total_bytes u64) ! {
	if header_len == 0 {
		return error('safetensors: JSON header length must be positive')
	}
	if header_len > safetensors_max_header_bytes {
		return error('safetensors: header size ${header_len} exceeds safety limit of ${safetensors_max_header_bytes} bytes')
	}
	if total_bytes < 8 || header_len > total_bytes - 8 {
		return error('safetensors: truncated header (declared ${header_len} bytes, available ${total_bytes - 8})')
	}
	if header_len > u64(max_int) {
		return error('safetensors: header size overflows addressable memory')
	}
}

fn parse_safetensors_header(header_json string, header_len u64, data_section_len u64) !SafetensorsHeader {
	decoded := json2.decode[json2.Any](header_json) or {
		return error('safetensors: malformed JSON header: ${err}')
	}
	root := match decoded {
		map[string]json2.Any {
			decoded
		}
		else {
			return error('safetensors: JSON header root must be an object')
		}
	}
	mut metadata := map[string]string{}
	mut tensors := map[string]SafetensorsTensorInfo{}
	mut ranges := []SafetensorsOffsetEntry{}

	for key, value in root {
		if key == '__metadata__' {
			meta_obj := match value {
				map[string]json2.Any {
					value
				}
				else {
					return error('safetensors: __metadata__ must be a JSON object')
				}
			}
			for mkey, mval in meta_obj {
				mstr := match mval {
					string { mval }
					else { return error('safetensors: __metadata__["${mkey}"] must be a string') }
				}
				metadata[mkey] = mstr
			}
			continue
		}
		validate_safetensors_tensor_name(key)!
		entry_obj := match value {
			map[string]json2.Any {
				value
			}
			else {
				return error('safetensors: entry "${key}" must be a JSON object')
			}
		}
		dtype_val := entry_obj['dtype'] or {
			return error('safetensors: entry "${key}" missing dtype')
		}
		dtype := match dtype_val {
			string { dtype_val }
			else { return error('safetensors: entry "${key}" dtype must be a string') }
		}
		elem_width := safetensors_dtype_width(dtype)!

		shape_val := entry_obj['shape'] or {
			return error('safetensors: entry "${key}" missing shape')
		}
		shape_arr := match shape_val {
			[]json2.Any { shape_val }
			else { return error('safetensors: entry "${key}" shape must be an array') }
		}
		mut shape := []int{cap: shape_arr.len}
		for dim_any in shape_arr {
			dim := safetensors_json_nonneg_int(dim_any, 'shape of "${key}"')!
			shape << dim
		}

		offsets_val := entry_obj['data_offsets'] or {
			return error('safetensors: entry "${key}" missing data_offsets')
		}
		offsets_arr := match offsets_val {
			[]json2.Any { offsets_val }
			else { return error('safetensors: entry "${key}" data_offsets must be an array') }
		}
		if offsets_arr.len != 2 {
			return error('safetensors: entry "${key}" data_offsets must have length 2')
		}
		begin := safetensors_json_u64(offsets_arr[0], 'data_offsets[0] of "${key}"')!
		end := safetensors_json_u64(offsets_arr[1], 'data_offsets[1] of "${key}"')!
		if begin > end {
			return error('safetensors: entry "${key}" has inverted data_offsets [${begin}, ${end}]')
		}
		if end > data_section_len {
			return error('safetensors: entry "${key}" data_offsets [${begin}, ${end}] exceed payload length ${data_section_len}')
		}
		numel := safetensors_shape_numel(shape)!
		if numel > max_u64 / u64(elem_width) {
			return error('safetensors: entry "${key}" byte count overflows u64')
		}
		expected_bytes := numel * u64(elem_width)
		if end - begin != expected_bytes {
			return error('safetensors: entry "${key}" byte span ${end - begin} does not match expected ${expected_bytes} bytes for dtype ${dtype} and shape ${shape}')
		}

		tensors[key] = SafetensorsTensorInfo{
			name:         key
			dtype:        dtype
			shape:        shape
			data_offsets: [begin, end]
		}
		ranges << SafetensorsOffsetEntry{
			name:  key
			begin: begin
			end:   end
		}
	}

	// Reject overlapping tensor byte spans (and out-of-order overlaps).
	ranges.sort_with_compare(fn (a &SafetensorsOffsetEntry, b &SafetensorsOffsetEntry) int {
		if a.begin < b.begin {
			return -1
		}
		if a.begin > b.begin {
			return 1
		}
		if a.end < b.end {
			return -1
		}
		if a.end > b.end {
			return 1
		}
		return 0
	})
	mut prev_end := u64(0)
	for r in ranges {
		if r.begin < prev_end {
			return error('safetensors: overlapping data_offsets at tensor "${r.name}" (${r.begin} < ${prev_end})')
		}
		prev_end = r.end
	}

	return SafetensorsHeader{
		header_len:  header_len
		data_offset: u64(8) + header_len
		metadata:    metadata
		tensors:     tensors
	}
}

fn safetensors_json_nonneg_int(val json2.Any, field string) !int {
	v := safetensors_json_u64(val, field)!
	if v > u64(max_int) {
		return error('safetensors: ${field} overflows int')
	}
	return int(v)
}

fn safetensors_json_u64(val json2.Any, field string) !u64 {
	match val {
		int {
			if val < 0 {
				return error('safetensors: ${field} must be non-negative')
			}
			return u64(val)
		}
		i64 {
			if val < 0 {
				return error('safetensors: ${field} must be non-negative')
			}
			return u64(val)
		}
		i32 {
			if val < 0 {
				return error('safetensors: ${field} must be non-negative')
			}
			return u64(val)
		}
		u64 {
			return val
		}
		u32 {
			return u64(val)
		}
		f64 {
			if !math.is_finite(val) || val < 0 || math.floor(val) != val || val > 9007199254740991.0 {
				return error('safetensors: ${field} must be a non-negative integer')
			}
			return u64(val)
		}
		else {
			return error('safetensors: ${field} must be an integer')
		}
	}
}

fn safetensors_shape_numel(shape []int) !u64 {
	mut numel := u64(1)
	for dim in shape {
		if dim < 0 {
			return error('safetensors: negative shape dimension ${dim}')
		}
		if dim == 0 {
			return u64(0)
		}
		if numel > max_u64 / u64(dim) {
			return error('safetensors: shape element count overflows u64')
		}
		numel *= u64(dim)
	}
	return numel
}

fn safetensors_dtype_width(dtype string) !int {
	return match dtype {
		'F32', 'I32' { 4 }
		'F64', 'I64' { 8 }
		'F16', 'BF16' { 2 }
		'U8', 'BOOL' { 1 }
		else { error('safetensors: unsupported dtype "${dtype}"') }
	}
}

fn safetensors_dtype_for_type[T]() !string {
	$if T is f32 {
		return 'F32'
	} $else $if T is f64 {
		return 'F64'
	} $else $if T is i32 {
		return 'I32'
	} $else $if T is int {
		return if sizeof(int) == 8 { 'I64' } else { 'I32' }
	} $else $if T is i64 {
		return 'I64'
	} $else $if T is u8 {
		return 'U8'
	} $else $if T is bool {
		return 'BOOL'
	} $else {
		return error('safetensors: unsupported V tensor element type ${T.name}')
	}
}

fn build_safetensors_header_json[T](names []string, tensors map[string]&vtl.Tensor[T], offsets []u64, dtype string, metadata map[string]string) string {
	mut sb := strings.new_builder(256)
	sb.write_u8(`{`)
	mut wrote_entry := false
	if metadata.len > 0 {
		sb.write_string('"__metadata__":{')
		mut meta_keys := metadata.keys()
		meta_keys.sort()
		for i, k in meta_keys {
			if i > 0 {
				sb.write_u8(`,`)
			}
			append_json_escaped_string(mut sb, k)
			sb.write_u8(`:`)
			append_json_escaped_string(mut sb, metadata[k])
		}
		sb.write_u8(`}`)
		wrote_entry = true
	}
	for idx, name in names {
		tensor := tensors[name] or { continue }
		if wrote_entry {
			sb.write_u8(`,`)
		}
		wrote_entry = true
		append_json_escaped_string(mut sb, name)
		sb.write_string(':{"dtype":"')
		sb.write_string(dtype)
		sb.write_string('","shape":[')
		for d_idx, dim in tensor.shape {
			if d_idx > 0 {
				sb.write_u8(`,`)
			}
			sb.write_string(dim.str())
		}
		sb.write_string('],"data_offsets":[')
		sb.write_string(offsets[idx * 2].str())
		sb.write_u8(`,`)
		sb.write_string(offsets[idx * 2 + 1].str())
		sb.write_string(']}')
	}
	sb.write_u8(`}`)
	return sb.str()
}

fn append_json_escaped_string(mut sb strings.Builder, s string) {
	sb.write_u8(`"`)
	for b in s.bytes() {
		match b {
			`"` {
				sb.write_string('\\"')
			}
			`\\` {
				sb.write_string('\\\\')
			}
			`\b` {
				sb.write_string('\\b')
			}
			`\f` {
				sb.write_string('\\f')
			}
			`\n` {
				sb.write_string('\\n')
			}
			`\r` {
				sb.write_string('\\r')
			}
			`\t` {
				sb.write_string('\\t')
			}
			else {
				if b < 0x20 {
					sb.write_string('\\u00')
					hex := '0123456789abcdef'
					sb.write_u8(hex[(b >> 4) & 0x0f])
					sb.write_u8(hex[b & 0x0f])
				} else {
					sb.write_u8(b)
				}
			}
		}
	}
	sb.write_u8(`"`)
}

fn safetensors_host_is_little_endian() bool {
	$if little_endian {
		return true
	} $else {
		return false
	}
}

fn write_safetensors_tensor_bytes[T](tensor &vtl.Tensor[T], mut dst []u8) ! {
	if tensor.size == 0 {
		return
	}
	is_contig := tensor.is_row_major_contiguous() && tensor.data.data.len == tensor.size
	if is_contig && safetensors_host_is_little_endian() {
		$if T is f32 || T is f64 || T is i32 || T is int || T is i64 || T is u8 {
			unsafe {
				vmemcpy(&dst[0], &u8(tensor.data.data.data), dst.len)
			}
			return
		} $else $if T is bool {
			for i in 0 .. tensor.size {
				dst[i] = if tensor.data.data[i] { u8(1) } else { u8(0) }
			}
			return
		}
	}
	values := if is_contig { tensor.data.data } else { tensor.to_array() }
	$if T is f32 {
		for i, v in values {
			binary.little_endian_put_u32(mut dst[i * 4..(i + 1) * 4], math.f32_bits(v))
		}
	} $else $if T is f64 {
		for i, v in values {
			binary.little_endian_put_u64(mut dst[i * 8..(i + 1) * 8], math.f64_bits(v))
		}
	} $else $if T is i32 {
		for i, v in values {
			binary.little_endian_put_u32(mut dst[i * 4..(i + 1) * 4], u32(v))
		}
	} $else $if T is int {
		if sizeof(int) == 8 {
			for i, v in values {
				binary.little_endian_put_u64(mut dst[i * 8..(i + 1) * 8], u64(v))
			}
		} else {
			for i, v in values {
				binary.little_endian_put_u32(mut dst[i * 4..(i + 1) * 4], u32(v))
			}
		}
	} $else $if T is i64 {
		for i, v in values {
			binary.little_endian_put_u64(mut dst[i * 8..(i + 1) * 8], u64(v))
		}
	} $else $if T is u8 {
		for i, v in values {
			dst[i] = v
		}
	} $else $if T is bool {
		for i, v in values {
			dst[i] = if v { u8(1) } else { u8(0) }
		}
	} $else {
		return error('safetensors: unsupported V tensor element type ${T.name}')
	}
}

fn decode_safetensors_entry[T](bytes []u8, data_offset u64, info SafetensorsTensorInfo) !&vtl.Tensor[T] {
	start_u64 := data_offset + info.data_offsets[0]
	end_u64 := data_offset + info.data_offsets[1]
	if end_u64 > u64(bytes.len) {
		return error('safetensors: tensor "${info.name}" payload out of bounds')
	}
	mut result := vtl.empty[T](info.shape, memory: .row_major)
	byte_len := int(end_u64 - start_u64)
	if result.size == 0 {
		return result
	}
	start := int(start_u64)
	src := bytes[start..start + byte_len]
	$if T is f32 {
		mut dst := unsafe { []f32(result.data.data) }
		if info.dtype == 'F32' {
			if safetensors_host_is_little_endian() {
				unsafe {
					vmemcpy(&u8(dst.data), &src[0], byte_len)
				}
			} else {
				for i in 0 .. result.size {
					dst[i] = math.f32_from_bits(binary.little_endian_u32(src[i * 4..]))
				}
			}
			return result
		}
		if info.dtype == 'F16' {
			for i in 0 .. result.size {
				h := binary.little_endian_u16(src[i * 2..])
				dst[i] = safetensors_f16_to_f32(h)
			}
			return result
		}
		if info.dtype == 'BF16' {
			for i in 0 .. result.size {
				b := binary.little_endian_u16(src[i * 2..])
				dst[i] = safetensors_bf16_to_f32(b)
			}
			return result
		}
		return error('safetensors: cannot decode dtype ${info.dtype} for tensor "${info.name}" into Tensor[f32]')
	} $else $if T is f64 {
		if info.dtype != 'F64' {
			return error('safetensors: expected F64 for tensor "${info.name}", got ${info.dtype}')
		}
		mut dst := unsafe { []f64(result.data.data) }
		if safetensors_host_is_little_endian() {
			unsafe {
				vmemcpy(&u8(dst.data), &src[0], byte_len)
			}
		} else {
			for i in 0 .. result.size {
				dst[i] = math.f64_from_bits(binary.little_endian_u64(src[i * 8..]))
			}
		}
		return result
	} $else $if T is i32 {
		if info.dtype != 'I32' {
			return error('safetensors: expected I32 for tensor "${info.name}", got ${info.dtype}')
		}
		mut dst := unsafe { []i32(result.data.data) }
		if safetensors_host_is_little_endian() {
			unsafe {
				vmemcpy(&u8(dst.data), &src[0], byte_len)
			}
		} else {
			for i in 0 .. result.size {
				dst[i] = i32(binary.little_endian_u32(src[i * 4..]))
			}
		}
		return result
	} $else $if T is int {
		expected_dtype := if sizeof(int) == 8 { 'I64' } else { 'I32' }
		if info.dtype != expected_dtype {
			return error('safetensors: expected ${expected_dtype} for tensor "${info.name}", got ${info.dtype}')
		}
		mut dst := unsafe { []int(result.data.data) }
		if safetensors_host_is_little_endian() {
			unsafe {
				vmemcpy(&u8(dst.data), &src[0], byte_len)
			}
		} else if sizeof(int) == 8 {
			for i in 0 .. result.size {
				dst[i] = int(i64(binary.little_endian_u64(src[i * 8..])))
			}
		} else {
			for i in 0 .. result.size {
				dst[i] = int(i32(binary.little_endian_u32(src[i * 4..])))
			}
		}
		return result
	} $else $if T is i64 {
		if info.dtype != 'I64' {
			return error('safetensors: expected I64 for tensor "${info.name}", got ${info.dtype}')
		}
		mut dst := unsafe { []i64(result.data.data) }
		if safetensors_host_is_little_endian() {
			unsafe {
				vmemcpy(&u8(dst.data), &src[0], byte_len)
			}
		} else {
			for i in 0 .. result.size {
				dst[i] = i64(binary.little_endian_u64(src[i * 8..]))
			}
		}
		return result
	} $else $if T is u8 {
		if info.dtype != 'U8' {
			return error('safetensors: expected U8 for tensor "${info.name}", got ${info.dtype}')
		}
		mut dst := unsafe { []u8(result.data.data) }
		unsafe {
			vmemcpy(&dst[0], &src[0], byte_len)
		}
		return result
	} $else $if T is bool {
		if info.dtype != 'BOOL' {
			return error('safetensors: expected BOOL for tensor "${info.name}", got ${info.dtype}')
		}
		mut dst := unsafe { []bool(result.data.data) }
		for i in 0 .. result.size {
			dst[i] = src[i] != 0
		}
		return result
	} $else {
		return error('safetensors: unsupported V tensor element type ${T.name}')
	}
}

// safetensors_f16_to_f32 converts an IEEE 754 binary16 bit pattern to f32,
// preserving signed zero, subnormals, infinities, and NaN.
@[inline]
fn safetensors_f16_to_f32(h u16) f32 {
	sign := u32(h >> 15) << 31
	exp := u32((h >> 10) & 0x1f)
	mant := u32(h & 0x3ff)
	if exp == 0 {
		if mant == 0 {
			return math.f32_from_bits(sign)
		}
		mut m := mant
		mut e := u32(127 - 14)
		for (m & 0x400) == 0 {
			m <<= 1
			e--
		}
		m &= 0x3ff
		return math.f32_from_bits(sign | (e << 23) | (m << 13))
	}
	if exp == 0x1f {
		if mant == 0 {
			return math.f32_from_bits(sign | u32(0x7f800000))
		}
		return math.f32_from_bits(sign | u32(0x7fc00000) | (mant << 13))
	}
	return math.f32_from_bits(sign | ((exp + u32(127 - 15)) << 23) | (mant << 13))
}

// safetensors_bf16_to_f32 converts a bfloat16 bit pattern to f32 by placing
// the 16 bits in the upper half of an IEEE 754 binary32 word.
@[inline]
fn safetensors_bf16_to_f32(b u16) f32 {
	return math.f32_from_bits(u32(b) << 16)
}
