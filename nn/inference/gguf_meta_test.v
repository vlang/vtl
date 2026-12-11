module inference

import encoding.binary
import math
import os

fn append_u32_le(mut buf []u8, v u32) {
	mut tmp := []u8{len: 4}
	binary.little_endian_put_u32(mut tmp, v)
	buf << tmp
}

fn append_u64_le(mut buf []u8, v u64) {
	mut tmp := []u8{len: 8}
	binary.little_endian_put_u64(mut tmp, v)
	buf << tmp
}

fn append_gguf_str(mut buf []u8, s string) {
	append_u64_le(mut buf, u64(s.len))
	buf << s.bytes()
}

fn build_synthetic_gguf_v3() []u8 {
	mut buf := []u8{}
	buf << `G`
	buf << `G`
	buf << `U`
	buf << `F`
	append_u32_le(mut buf, 3) // version 3
	append_u64_le(mut buf, 2) // 2 tensors
	append_u64_le(mut buf, 3) // 3 kv entries

	// KV 1: general.architecture = "llama"
	append_gguf_str(mut buf, 'general.architecture')
	append_u32_le(mut buf, 8)
	append_gguf_str(mut buf, 'llama')

	// KV 2: llama.block_count = 2 (u32)
	append_gguf_str(mut buf, 'llama.block_count')
	append_u32_le(mut buf, 4)
	append_u32_le(mut buf, 2)

	// KV 3: llama.attention.layer_norm_rms_epsilon = 1e-5 (f32)
	append_gguf_str(mut buf, 'llama.attention.layer_norm_rms_epsilon')
	append_u32_le(mut buf, 6)
	append_u32_le(mut buf, math.f32_bits(f32(1e-5)))

	// Tensor 1: tok_embd.weight [64, 32] Q8_0 (64*32 = 2048 elems -> 64 blocks * 34 B = 2176 B)
	append_gguf_str(mut buf, 'tok_embd.weight')
	append_u32_le(mut buf, 2)
	append_u64_le(mut buf, 64)
	append_u64_le(mut buf, 32)
	append_u32_le(mut buf, 8) // q8_0
	append_u64_le(mut buf, 0) // offset 0

	// Tensor 2: blk.0.attn_q.weight [32, 32] Q4_0 (32*32 = 1024 elems -> 32 blocks * 18 B = 576 B)
	append_gguf_str(mut buf, 'blk.0.attn_q.weight')
	append_u32_le(mut buf, 2)
	append_u64_le(mut buf, 32)
	append_u64_le(mut buf, 32)
	append_u32_le(mut buf, 2) // q4_0
	append_u64_le(mut buf, 2176) // aligned to 32 (2176 % 32 == 0)

	for (buf.len % 32) != 0 {
		buf << u8(0)
	}
	// Pad synthetic tensor payload (2176 + 576 = 2752 bytes)
	for _ in 0 .. 2752 {
		buf << u8(0)
	}
	return buf
}

fn test_parse_synthetic_gguf_v3_header_and_file() {
	bytes := build_synthetic_gguf_v3()
	meta := parse_gguf_bytes(bytes, u64(bytes.len)) or { panic(err) }
	assert meta.version == 3
	assert meta.alignment == 32
	assert meta.get_string('general.architecture') or { panic(err) } == 'llama'
	assert meta.get_u32('llama.block_count') or { panic(err) } == 2
	assert math.abs(meta.get_f32('llama.attention.layer_norm_rms_epsilon') or { panic(err) } - 1e-5) < 1e-9
	assert meta.optional_u32('split.count', 1) or { panic(err) } == 1
	assert meta.tensor_order == ['tok_embd.weight', 'blk.0.attn_q.weight']

	t0 := meta.tensor_descriptor('tok_embd.weight') or { panic(err) }
	assert t0.dtype == .q8_0
	assert t0.dims == [u64(64), u64(32)]
	assert t0.byte_size == 2176

	t1 := meta.tensor_descriptor('blk.0.attn_q.weight') or { panic(err) }
	assert t1.dtype == .q4_0
	assert t1.byte_size == 576
	assert meta.total_tensor_bytes() == 2752

	tmp_path := os.join_path(os.temp_dir(), 'vtl_gguf_meta_test_${os.getpid()}.gguf')
	os.write_file_array(tmp_path, bytes) or { panic(err) }
	defer {
		os.rm(tmp_path) or {}
	}
	from_file := read_gguf_metadata(tmp_path) or { panic(err) }
	assert from_file.total_tensor_bytes() == 2752
	assert from_file.data_offset == meta.data_offset
}

fn test_gguf_rejects_bad_magic_and_truncated_span() {
	mut bad := build_synthetic_gguf_v3()
	bad[0] = `X`
	if _ := parse_gguf_bytes(bad, u64(bad.len)) {
		assert false, 'expected error for invalid GGUF magic'
	}

	good := build_synthetic_gguf_v3()
	if _ := parse_gguf_bytes(good, u64(good.len - 100)) {
		assert false, 'expected error when tensor data exceeds file size'
	}
}

fn test_gguf_rejects_tensor_byte_size_u64_overflow() {
	mut buf := []u8{}
	buf << `G`
	buf << `G`
	buf << `U`
	buf << `F`
	append_u32_le(mut buf, 3)
	append_u64_le(mut buf, 1) // 1 tensor
	append_u64_le(mut buf, 0) // 0 kv
	append_gguf_str(mut buf, 'huge.weight')
	append_u32_le(mut buf, 1)
	append_u64_le(mut buf, u64(1) << 62) // num_elems <= max_i64, but * 4 bytes would wrap u64
	append_u32_le(mut buf, 0) // f32 (4 bytes)
	append_u64_le(mut buf, 0)
	for (buf.len % 32) != 0 {
		buf << u8(0)
	}
	if _ := parse_gguf_bytes(buf, u64(buf.len)) {
		assert false, 'expected error for overflowing tensor byte_size'
	}
}
