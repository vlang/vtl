module inference

import math
import vtl

fn test_q8_0_and_q4_0_roundtrip_and_matvec() {
	rows := 4
	cols := 64
	mut weights := []f32{len: rows * cols}
	for i in 0 .. weights.len {
		weights[i] = f32(math.sin(f64(i) * 0.13) * 1.5)
	}
	mut input := []f32{len: cols}
	for j in 0 .. cols {
		input[j] = f32(math.cos(f64(j) * 0.21))
	}

	mut ref_out := []f32{len: rows}
	for r in 0 .. rows {
		mut s := f32(0.0)
		for c in 0 .. cols {
			s += weights[r * cols + c] * input[c]
		}
		ref_out[r] = s
	}

	q8_bytes := quantize_q8_0(weights) or { panic(err) }
	q8_deq := dequantize_q8_0(q8_bytes, weights.len) or { panic(err) }
	for i in 0 .. weights.len {
		assert math.abs(q8_deq[i] - weights[i]) < 0.03
	}
	y_q8 := matvec_q8_0(q8_bytes, rows, cols, input) or { panic(err) }
	for r in 0 .. rows {
		assert math.abs(y_q8[r] - ref_out[r]) < 0.15
	}

	q4_bytes := quantize_q4_0(weights) or { panic(err) }
	q4_deq := dequantize_q4_0(q4_bytes, weights.len) or { panic(err) }
	y_q4 := matvec_q4_0(q4_bytes, rows, cols, input) or { panic(err) }
	for r in 0 .. rows {
		mut deq_dot := f32(0.0)
		for c in 0 .. cols {
			deq_dot += q4_deq[r * cols + c] * input[c]
		}
		assert math.abs(y_q4[r] - deq_dot) < 1e-4
		assert math.abs(y_q4[r] - ref_out[r]) < 2.0
	}

	// Tensor bridge check (1D & 2D batch >= 4)
	t_in := vtl.from_array[f32](input, [cols]) or { panic(err) }
	t_out := matmul_q8_0_tensor(q8_bytes, rows, cols, t_in) or { panic(err) }
	assert t_out.shape == [rows]
	t_arr := t_out.to_array()
	for r in 0 .. rows {
		assert math.abs(t_arr[r] - y_q8[r]) < 1e-5
	}

	mut batch_in := []f32{cap: 4 * cols}
	for _ in 0 .. 4 {
		batch_in << input
	}
	t_batch := vtl.from_array[f32](batch_in, [4, cols]) or { panic(err) }
	t_bout := matmul_q4_0_tensor(q4_bytes, rows, cols, t_batch) or { panic(err) }
	assert t_bout.shape == [4, rows]
	b_arr := t_bout.to_array()
	for r in 0 .. rows {
		assert math.abs(b_arr[r] - y_q4[r]) < 1e-4
	}
}

fn test_quantized_kv_cache_attention_matches_f32() {
	cfg_f32 := KvCacheConfig{
		num_layers:   2
		num_kv_heads: 2
		head_dim:     32
		max_seq_len:  8
		quant:        .f32
	}
	cfg_q8 := KvCacheConfig{
		num_layers:   2
		num_kv_heads: 2
		head_dim:     32
		max_seq_len:  8
		quant:        .q8_0
	}
	cfg_q4 := KvCacheConfig{
		num_layers:   2
		num_kv_heads: 2
		head_dim:     32
		max_seq_len:  8
		quant:        .q4_0
	}
	mut c_f32 := new_kv_cache(cfg_f32) or { panic(err) }
	mut c_q8 := new_kv_cache(cfg_q8) or { panic(err) }
	mut c_q4 := new_kv_cache(cfg_q4) or { panic(err) }

	assert c_q8.memory_bytes() < c_f32.memory_bytes()
	assert c_q4.memory_bytes() < c_q8.memory_bytes()

	for pos in 0 .. 3 {
		mut k := []f32{len: 64}
		mut v := []f32{len: 64}
		for i in 0 .. 64 {
			k[i] = f32(math.sin(f64(pos * 64 + i) * 0.19))
			v[i] = f32(math.cos(f64(pos * 64 + i) * 0.11))
		}
		c_f32.store_kv(0, pos, k, v) or { panic(err) }
		c_q8.store_kv(0, pos, k, v) or { panic(err) }
		c_q4.store_kv(0, pos, k, v) or { panic(err) }
	}

	mut q := []f32{len: 32}
	for i in 0 .. 32 {
		q[i] = f32(0.5 * math.sin(f64(i) * 0.3))
	}
	attn_f32 := c_f32.attention_head(0, q, 2, 4, 3) or { panic(err) }
	attn_q8 := c_q8.attention_head(0, q, 2, 4, 3) or { panic(err) }
	attn_q4 := c_q4.attention_head(0, q, 2, 4, 3) or { panic(err) }
	assert attn_f32.len == 32
	for i in 0 .. 32 {
		assert math.abs(attn_q8[i] - attn_f32[i]) < 0.02
		assert math.abs(attn_q4[i] - attn_f32[i]) < 0.12
	}
}

fn test_quantized_kv_cache_rejects_bad_head_dim() {
	if _ := new_kv_cache(KvCacheConfig{
		num_layers:   1
		num_kv_heads: 1
		head_dim:     24
		max_seq_len:  4
		quant:        .q8_0
	}) {
		assert false, 'expected error when head_dim is not a multiple of 32 for Q8_0'
	}
}

fn test_rejects_int_overflow_in_kv_cache_and_matvec() {
	if _ := new_kv_cache(KvCacheConfig{
		num_layers:   1
		num_kv_heads: 100000
		head_dim:     100016 // 100000 * 100016 overflows 32-bit int
		max_seq_len:  1
		quant:        .f32
	}) {
		assert false, 'expected error for 32-bit int overflow in KV row elements'
	}
	if _ := matvec_q8_0([]u8{}, 100_000_000, 64, []f32{len: 64}) {
		assert false, 'expected error for 32-bit int overflow in matvec_q8_0 byte count'
	}
	if _ := matvec_q4_0([]u8{}, 100_000_000, 64, []f32{len: 64}) {
		assert false, 'expected error for 32-bit int overflow in matvec_q4_0 byte count'
	}
}
