module models

import encoding.binary
import math
import os
import vtl

fn make_raw_safetensors(header_json string, data []u8) []u8 {
	hb := header_json.bytes()
	mut out := []u8{len: 8 + hb.len + data.len}
	binary.little_endian_put_u64(mut out[..8], u64(hb.len))
	for i, b in hb {
		out[8 + i] = b
	}
	for i, b in data {
		out[8 + hb.len + i] = b
	}
	return out
}

fn test_safetensors_roundtrip_f32_and_byte_layout() ! {
	path := os.join_path(os.temp_dir(), 'vtl_test_f32_${os.getpid()}.safetensors')
	defer {
		os.rm(path) or {}
	}
	w := vtl.from_array([f32(1.5), -2.25, 3.0, 0.5, -1.0, 4.75], [2, 3])!
	b := vtl.from_array([f32(0.25), -0.5], [2])!
	save_safetensors[f32](path, {
		'layer.weight': w
		'layer.bias':   b
	},
		metadata: {
			'format': 'pt'
		}
	)!

	header := inspect_safetensors_header(path)!
	assert header.metadata['format'] == 'pt'
	assert header.tensors.len == 2
	assert header.tensors['layer.bias'].dtype == 'F32'
	assert header.tensors['layer.bias'].shape == [2]
	assert header.tensors['layer.bias'].data_offsets == [u64(0), 8]
	assert header.tensors['layer.weight'].dtype == 'F32'
	assert header.tensors['layer.weight'].shape == [2, 3]
	assert header.tensors['layer.weight'].data_offsets == [u64(8), 32]

	// Verify exact Hugging Face Safetensors binary framing: 8-byte LE header len + JSON + raw LE payload.
	raw := os.read_bytes(path)!
	declared_len := binary.little_endian_u64(raw[..8])
	assert declared_len == header.header_len
	assert raw.len == 8 + int(declared_len) + 32
	expected_json := '{"__metadata__":{"format":"pt"},"layer.bias":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"layer.weight":{"dtype":"F32","shape":[2,3],"data_offsets":[8,32]}}'
	assert raw[8..8 + int(declared_len)].bytestr() == expected_json

	loaded := load_safetensors[f32](path)!
	lw := loaded['layer.weight'] or { panic('missing layer.weight') }
	lb := loaded['layer.bias'] or { panic('missing layer.bias') }
	assert lw.shape == [2, 3]
	assert lw.to_array() == w.to_array()
	assert lb.shape == [2]
	assert lb.to_array() == b.to_array()
}

fn test_safetensors_roundtrip_f64_i32_i64_u8_bool() ! {
	t_f64 := vtl.from_array([1.25, -3.5, 0.0, 42.125], [2, 2])!
	dec_f64 := decode_safetensors[f64](encode_safetensors[f64]({
		'x': t_f64
	})!)!
	x_f64 := dec_f64['x'] or { panic('missing x') }
	assert x_f64.to_array() == t_f64.to_array()

	t_i32 := vtl.from_array([i32(-7), 0, 123456], [3])!
	dec_i32 := decode_safetensors[i32](encode_safetensors[i32]({
		'ids': t_i32
	})!)!
	ids_i32 := dec_i32['ids'] or { panic('missing ids') }
	assert ids_i32.to_array() == t_i32.to_array()

	t_i64 := vtl.from_array([i64(-9000000000), 42, 9000000000], [3])!
	dec_i64 := decode_safetensors[i64](encode_safetensors[i64]({
		'tok': t_i64
	})!)!
	tok_i64 := dec_i64['tok'] or { panic('missing tok') }
	assert tok_i64.to_array() == t_i64.to_array()

	t_u8 := vtl.from_array([u8(0), 127, 255], [3])!
	dec_u8 := decode_safetensors[u8](encode_safetensors[u8]({
		'q': t_u8
	})!)!
	q_u8 := dec_u8['q'] or { panic('missing q') }
	assert q_u8.to_array() == t_u8.to_array()

	t_bool := vtl.from_array([true, false, true, false], [2, 2])!
	dec_bool := decode_safetensors[bool](encode_safetensors[bool]({
		'mask': t_bool
	})!)!
	mask_bool := dec_bool['mask'] or { panic('missing mask') }
	assert mask_bool.to_array() == t_bool.to_array()
}

fn test_safetensors_f16_and_bf16_safe_decode_to_f32() ! {
	// F16 bit patterns:
	// 0x3c00 = 1.0, 0xc000 = -2.0, 0x0001 = 2^-24 (subnormal = 5.9604645e-8), 0x7c00 = +Inf
	mut f16_data := []u8{len: 8}
	binary.little_endian_put_u16(mut f16_data[0..2], u16(0x3c00))
	binary.little_endian_put_u16(mut f16_data[2..4], u16(0xc000))
	binary.little_endian_put_u16(mut f16_data[4..6], u16(0x0001))
	binary.little_endian_put_u16(mut f16_data[6..8], u16(0x7c00))

	// BF16 bit patterns:
	// 0x3f80 = 1.0, 0xbf80 = -1.0, 0x4049 = ~3.140625, 0x7fc0 = NaN
	mut bf16_data := []u8{len: 8}
	binary.little_endian_put_u16(mut bf16_data[0..2], u16(0x3f80))
	binary.little_endian_put_u16(mut bf16_data[2..4], u16(0xbf80))
	binary.little_endian_put_u16(mut bf16_data[4..6], u16(0x4049))
	binary.little_endian_put_u16(mut bf16_data[6..8], u16(0x7fc0))

	mut payload := []u8{}
	payload << f16_data
	payload << bf16_data
	header := '{"half":{"dtype":"F16","shape":[4],"data_offsets":[0,8]},"bhalf":{"dtype":"BF16","shape":[4],"data_offsets":[8,16]}}'
	raw := make_raw_safetensors(header, payload)

	loaded := decode_safetensors[f32](raw)!
	half := loaded['half'] or { panic('missing half') }
	assert half.get_nth(0) == f32(1.0)
	assert half.get_nth(1) == f32(-2.0)
	assert math.abs(f64(half.get_nth(2)) - math.pow(2.0, -24.0)) < 1e-12
	assert math.is_inf(f64(half.get_nth(3)), 1)

	bhalf := loaded['bhalf'] or { panic('missing bhalf') }
	assert bhalf.get_nth(0) == f32(1.0)
	assert bhalf.get_nth(1) == f32(-1.0)
	assert math.abs(f64(bhalf.get_nth(2)) - 3.140625) < 1e-6
	assert math.is_nan(f64(bhalf.get_nth(3)))
}

fn test_safetensors_non_contiguous_and_empty_tensor_roundtrip() ! {
	t_view := vtl.from_array([f32(1.0), 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])!.t()!
	t_empty := vtl.zeros[f32]([0, 4])
	bytes := encode_safetensors[f32]({
		'transposed': t_view
		'empty':      t_empty
	})!
	decoded := decode_safetensors[f32](bytes)!
	transposed_t := decoded['transposed'] or { panic('missing transposed') }
	empty_t := decoded['empty'] or { panic('missing empty') }
	assert transposed_t.shape == [3, 2]
	assert transposed_t.to_array() == [f32(1.0), 4.0, 2.0, 5.0, 3.0, 6.0]
	assert empty_t.shape == [0, 4]
	assert empty_t.size == 0
}

fn test_safetensors_decode_single_tensor_from_mixed_dtypes() ! {
	mut payload := []u8{len: 12}
	binary.little_endian_put_u32(mut payload[0..4], math.f32_bits(f32(2.5)))
	binary.little_endian_put_u64(mut payload[4..12], u64(77))
	header := '{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"tok":{"dtype":"I64","shape":[1],"data_offsets":[4,12]}}'
	raw := make_raw_safetensors(header, payload)
	w := decode_safetensors_tensor[f32](raw, 'w')!
	tok := decode_safetensors_tensor[i64](raw, 'tok')!
	assert w.get_nth(0) == f32(2.5)
	assert tok.get_nth(0) == i64(77)
}

fn test_safetensors_rejects_truncated_header() {
	if _ := inspect_safetensors_header_bytes([u8(1), 0, 0]) {
		assert false, 'expected <8 byte payload to fail'
	}
	mut truncated := []u8{len: 12}
	binary.little_endian_put_u64(mut truncated[..8], u64(64))
	if _ := inspect_safetensors_header_bytes(truncated) {
		assert false, 'expected truncated JSON header to fail'
	}
}

fn test_safetensors_rejects_excessive_header_size() {
	mut huge := []u8{len: 16}
	binary.little_endian_put_u64(mut huge[..8], u64(200 * 1024 * 1024))
	if _ := inspect_safetensors_header_bytes(huge) {
		assert false, 'expected excessive header size to fail'
	}
}

fn test_safetensors_rejects_overlapping_data_offsets() {
	header := '{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}}'
	raw := make_raw_safetensors(header, []u8{len: 12})
	if _ := decode_safetensors[f32](raw) {
		assert false, 'expected overlapping data_offsets to fail'
	}
}

fn test_safetensors_rejects_out_of_bounds_data_offsets() {
	header := '{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}'
	raw := make_raw_safetensors(header, []u8{len: 4})
	if _ := decode_safetensors[f32](raw) {
		assert false, 'expected out-of-bounds data_offsets to fail'
	}
}

fn test_safetensors_rejects_byte_length_mismatch() {
	header := '{"a":{"dtype":"F32","shape":[3],"data_offsets":[0,8]}}'
	raw := make_raw_safetensors(header, []u8{len: 8})
	if _ := decode_safetensors[f32](raw) {
		assert false, 'expected byte span mismatch to fail'
	}
}

fn test_safetensors_rejects_path_traversal() {
	if _ := load_safetensors[f32]('../outside.safetensors') {
		assert false, 'expected file path traversal to fail'
	}
	header := '{"../secret":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
	raw := make_raw_safetensors(header, []u8{len: 4})
	if _ := decode_safetensors[f32](raw) {
		assert false, 'expected tensor name path traversal to fail'
	}
}
