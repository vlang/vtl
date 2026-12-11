module inference

import encoding.binary
import math
import vsl.blas as vsl_blas
import vtl

// ggml_block_size is the standard 32-element block size for GGML Q4_0 and Q8_0 formats.
pub const ggml_block_size = 32

// q4_0_block_bytes is the byte size of one Q4_0 block (2B f16 scale + 16B packed nibbles).
pub const q4_0_block_bytes = 18

// q8_0_block_bytes is the byte size of one Q8_0 block (2B f16 scale + 32B signed int8 weights).
pub const q8_0_block_bytes = 34

// KvQuantKind selects storage precision for `QuantizedKvCache`.
pub enum KvQuantKind {
	f32
	q8_0
	q4_0
}

// KvCacheConfig configures dimensions and quantization format for `QuantizedKvCache`.
@[params]
pub struct KvCacheConfig {
pub:
	num_layers   int
	num_kv_heads int
	head_dim     int
	max_seq_len  int
	quant        KvQuantKind = .q8_0
}

// QuantizedKvCache stores transformer K/V cache vectors in `f32`, `Q8_0`, or `Q4_0` format
// and supports GQA attention scoring via `vsl.blas`.
pub struct QuantizedKvCache {
pub:
	num_layers   int
	num_kv_heads int
	head_dim     int
	max_seq_len  int
	quant        KvQuantKind
	row_bytes    int
pub mut:
	seq_len int
	keys    []u8
	values  []u8
}

// f16_to_f32 converts an IEEE-754 binary16 bit pattern to `f32`.
@[inline]
pub fn f16_to_f32(bits u16) f32 {
	sign := u32(bits & 0x8000) << 16
	exp := u32(bits >> 10) & 31
	mant := u32(bits & 1023)
	return match exp {
		0 {
			if mant == 0 {
				math.f32_from_bits(sign)
			} else {
				magnitude := f32(mant) * f32(1.0 / 16777216.0)
				math.f32_from_bits(math.f32_bits(magnitude) | sign)
			}
		}
		31 {
			math.f32_from_bits(sign | 0x7f800000 | (mant << 13))
		}
		else {
			math.f32_from_bits(sign | ((exp + 112) << 23) | (mant << 13))
		}
	}
}

// f32_to_f16 converts an `f32` value to the nearest IEEE-754 binary16 bit pattern.
@[inline]
pub fn f32_to_f16(val f32) u16 {
	bits := math.f32_bits(val)
	sign := u16((bits >> 16) & 0x8000)
	exp := int((bits >> 23) & 0xff)
	mant := bits & 0x7fffff
	if exp == 255 {
		if mant != 0 {
			return sign | 0x7e00
		}
		return sign | 0x7c00
	}
	unbiased := exp - 127 + 15
	if unbiased >= 31 {
		return sign | 0x7c00
	}
	if unbiased <= 0 {
		if unbiased < -10 {
			return sign
		}
		m := (mant | 0x800000) >> u32(1 - unbiased + 13)
		return sign | u16(m)
	}
	rounded := mant + 0x1000
	if rounded >= 0x800000 {
		if unbiased + 1 >= 31 {
			return sign | 0x7c00
		}
		return sign | u16((unbiased + 1) << 10)
	}
	return sign | u16(unbiased << 10) | u16(rounded >> 13)
}

fn check_block_multiple(n int, label string) !int {
	if n <= 0 || (n % ggml_block_size) != 0 {
		return error('vtl.nn.inference: ${label} length ${n} must be a positive multiple of ${ggml_block_size}')
	}
	return n / ggml_block_size
}

// quantize_q8_0 encodes `src` (length multiple of 32) into packed GGML Q8_0 blocks.
pub fn quantize_q8_0(src []f32) ![]u8 {
	num_blocks := check_block_multiple(src.len, 'quantize_q8_0')!
	mut out := []u8{len: num_blocks * q8_0_block_bytes}
	for b in 0 .. num_blocks {
		base_in := b * ggml_block_size
		mut max_abs := f32(0.0)
		for i in 0 .. ggml_block_size {
			v := src[base_in + i]
			if math.is_nan(v) || math.is_inf(v, 0) {
				return error('vtl.nn.inference: non-finite value at index ${base_in + i} in quantize_q8_0')
			}
			av := if v < 0.0 { -v } else { v }
			if av > max_abs {
				max_abs = av
			}
		}
		d := max_abs / f32(127.0)
		d_bits := f32_to_f16(d)
		scale := f16_to_f32(d_bits)
		inv_d := if scale != 0.0 { f32(1.0) / scale } else { f32(0.0) }
		base_out := b * q8_0_block_bytes
		binary.little_endian_put_u16(mut out[base_out..base_out + 2], d_bits)
		for i in 0 .. ggml_block_size {
			mut q := int(math.round(f64(src[base_in + i] * inv_d)))
			if q < -127 {
				q = -127
			} else if q > 127 {
				q = 127
			}
			out[base_out + 2 + i] = u8(i8(q))
		}
	}
	return out
}

// dequantize_q8_0 decodes `num_elements` values from packed GGML Q8_0 blocks.
@[direct_array_access]
pub fn dequantize_q8_0(packed []u8, num_elements int) ![]f32 {
	num_blocks := check_block_multiple(num_elements, 'dequantize_q8_0')!
	if packed.len != num_blocks * q8_0_block_bytes {
		return error('vtl.nn.inference: expected ${num_blocks * q8_0_block_bytes} Q8_0 bytes, got ${packed.len}')
	}
	mut out := []f32{len: num_elements}
	for b in 0 .. num_blocks {
		base := b * q8_0_block_bytes
		scale := f16_to_f32(binary.little_endian_u16_at(packed, base))
		dst := b * ggml_block_size
		for i in 0 .. ggml_block_size {
			out[dst + i] = scale * f32(i8(packed[base + 2 + i]))
		}
	}
	return out
}

// quantize_q4_0 encodes `src` (length multiple of 32) into packed GGML Q4_0 blocks (low nibble = [0..15], high nibble = [16..31]).
pub fn quantize_q4_0(src []f32) ![]u8 {
	num_blocks := check_block_multiple(src.len, 'quantize_q4_0')!
	mut out := []u8{len: num_blocks * q4_0_block_bytes}
	for b in 0 .. num_blocks {
		base_in := b * ggml_block_size
		mut max_abs := f32(0.0)
		mut signed_max := f32(0.0)
		for i in 0 .. ggml_block_size {
			v := src[base_in + i]
			if math.is_nan(v) || math.is_inf(v, 0) {
				return error('vtl.nn.inference: non-finite value at index ${base_in + i} in quantize_q4_0')
			}
			av := if v < 0.0 { -v } else { v }
			if av > max_abs {
				max_abs = av
				signed_max = v
			}
		}
		d := signed_max / f32(-8.0)
		d_bits := f32_to_f16(d)
		scale := f16_to_f32(d_bits)
		inv_d := if scale != 0.0 { f32(1.0) / scale } else { f32(0.0) }
		base_out := b * q4_0_block_bytes
		binary.little_endian_put_u16(mut out[base_out..base_out + 2], d_bits)
		for i in 0 .. ggml_block_size / 2 {
			mut q0 := int(math.round(f64(src[base_in + i] * inv_d))) + 8
			mut q1 := int(math.round(f64(src[base_in + ggml_block_size / 2 + i] * inv_d))) + 8
			if q0 < 0 {
				q0 = 0
			} else if q0 > 15 {
				q0 = 15
			}
			if q1 < 0 {
				q1 = 0
			} else if q1 > 15 {
				q1 = 15
			}
			out[base_out + 2 + i] = u8((u32(q1) << 4) | u32(q0))
		}
	}
	return out
}

// dequantize_q4_0 decodes `num_elements` values from packed GGML Q4_0 blocks.
@[direct_array_access]
pub fn dequantize_q4_0(packed []u8, num_elements int) ![]f32 {
	num_blocks := check_block_multiple(num_elements, 'dequantize_q4_0')!
	if packed.len != num_blocks * q4_0_block_bytes {
		return error('vtl.nn.inference: expected ${num_blocks * q4_0_block_bytes} Q4_0 bytes, got ${packed.len}')
	}
	mut out := []f32{len: num_elements}
	for b in 0 .. num_blocks {
		base := b * q4_0_block_bytes
		scale := f16_to_f32(binary.little_endian_u16_at(packed, base))
		dst := b * ggml_block_size
		for i in 0 .. ggml_block_size / 2 {
			byte_val := packed[base + 2 + i]
			out[dst + i] = scale * f32(int(byte_val & 15) - 8)
			out[dst + ggml_block_size / 2 + i] = scale * f32(int(byte_val >> 4) - 8)
		}
	}
	return out
}

// matvec_q8_0 computes `y = W * x` where `W` (`[rows, cols]`) is stored row-major in packed Q8_0 blocks.
@[direct_array_access]
pub fn matvec_q8_0(packed_weights []u8, rows int, cols int, input []f32) ![]f32 {
	if rows <= 0 {
		return error('vtl.nn.inference: rows must be positive, got ${rows}')
	}
	blocks_per_row := check_block_multiple(cols, 'matvec_q8_0 cols')!
	if input.len != cols {
		return error('vtl.nn.inference: input length ${input.len} != cols ${cols}')
	}
	row_bytes_64 := i64(blocks_per_row) * i64(q8_0_block_bytes)
	if row_bytes_64 <= 0 || row_bytes_64 > i64(max_int) {
		return error('vtl.nn.inference: row byte width ${row_bytes_64} overflows int')
	}
	total_bytes_64 := i64(rows) * row_bytes_64
	if total_bytes_64 > i64(max_int) || total_bytes_64 != i64(packed_weights.len) {
		return error('vtl.nn.inference: expected ${total_bytes_64} Q8_0 weight bytes, got ${packed_weights.len}')
	}
	row_bytes := int(row_bytes_64)
	mut out := []f32{len: rows}
	for r in 0 .. rows {
		mut sum := f32(0.0)
		mut block_off := r * row_bytes
		for b in 0 .. blocks_per_row {
			scale := f16_to_f32(binary.little_endian_u16_at(packed_weights, block_off))
			col_base := b * ggml_block_size
			mut dot := f32(0.0)
			for j in 0 .. ggml_block_size {
				dot += f32(i8(packed_weights[block_off + 2 + j])) * input[col_base + j]
			}
			sum += scale * dot
			block_off += q8_0_block_bytes
		}
		out[r] = sum
	}
	return out
}

// matvec_q4_0 computes `y = W * x` where `W` (`[rows, cols]`) is stored row-major in packed Q4_0 blocks.
@[direct_array_access]
pub fn matvec_q4_0(packed_weights []u8, rows int, cols int, input []f32) ![]f32 {
	if rows <= 0 {
		return error('vtl.nn.inference: rows must be positive, got ${rows}')
	}
	blocks_per_row := check_block_multiple(cols, 'matvec_q4_0 cols')!
	if input.len != cols {
		return error('vtl.nn.inference: input length ${input.len} != cols ${cols}')
	}
	row_bytes_64 := i64(blocks_per_row) * i64(q4_0_block_bytes)
	if row_bytes_64 <= 0 || row_bytes_64 > i64(max_int) {
		return error('vtl.nn.inference: row byte width ${row_bytes_64} overflows int')
	}
	total_bytes_64 := i64(rows) * row_bytes_64
	if total_bytes_64 > i64(max_int) || total_bytes_64 != i64(packed_weights.len) {
		return error('vtl.nn.inference: expected ${total_bytes_64} Q4_0 weight bytes, got ${packed_weights.len}')
	}
	row_bytes := int(row_bytes_64)
	mut out := []f32{len: rows}
	for r in 0 .. rows {
		mut sum := f32(0.0)
		mut block_off := r * row_bytes
		for b in 0 .. blocks_per_row {
			scale := f16_to_f32(binary.little_endian_u16_at(packed_weights, block_off))
			col_base := b * ggml_block_size
			mut lo := f32(0.0)
			mut hi := f32(0.0)
			for j in 0 .. ggml_block_size / 2 {
				v := packed_weights[block_off + 2 + j]
				lo += f32(int(v & 15) - 8) * input[col_base + j]
				hi += f32(int(v >> 4) - 8) * input[col_base + ggml_block_size / 2 + j]
			}
			sum += scale * (lo + hi)
			block_off += q4_0_block_bytes
		}
		out[r] = sum
	}
	return out
}

fn matmul_quant_tensor(packed_weights []u8, rows int, cols int, input &vtl.Tensor[f32], q4 bool) !&vtl.Tensor[f32] {
	if input.rank() == 1 {
		if input.shape[0] != cols {
			return error('vtl.nn.inference: tensor input length ${input.shape[0]} != cols ${cols}')
		}
		in_arr := input.to_array()
		y := if q4 {
			matvec_q4_0(packed_weights, rows, cols, in_arr)!
		} else {
			matvec_q8_0(packed_weights, rows, cols, in_arr)!
		}
		return vtl.from_array[f32](y, [rows])!
	}
	if input.rank() == 2 {
		batch := input.shape[0]
		if input.shape[1] != cols {
			return error('vtl.nn.inference: tensor input cols ${input.shape[1]} != ${cols}')
		}
		// Dequantize weight rows once for batch >= 4 and call vsl.blas.sgemv/matmul, or run per-row matvec for small batches.
		if rows <= 0 || cols <= 0 {
			return error('vtl.nn.inference: rows and cols must be positive')
		}
		in_arr := input.to_array()
		if batch >= 4 {
			total_w_64 := i64(rows) * i64(cols)
			batch_rows_64 := i64(batch) * i64(rows)
			if total_w_64 > i64(max_int) || batch_rows_64 > i64(max_int) {
				return error('vtl.nn.inference: matrix dimensions [${rows}, ${cols}] (batch=${batch}) overflow int')
			}
			total_w := int(total_w_64)
			w_f32 := if q4 {
				dequantize_q4_0(packed_weights, total_w)!
			} else {
				dequantize_q8_0(packed_weights, total_w)!
			}
			mut out := []f32{len: batch * rows}
			for b_idx in 0 .. batch {
				x_slice := in_arr[b_idx * cols..(b_idx + 1) * cols]
				mut y_slice := []f32{len: rows}
				vsl_blas.sgemv(.no_trans, rows, cols, 1.0, w_f32, cols, x_slice, 1, 0.0, mut
					y_slice, 1)
				for r in 0 .. rows {
					out[b_idx * rows + r] = y_slice[r]
				}
			}
			return vtl.from_array[f32](out, [batch, rows])!
		}
		mut out := []f32{cap: batch * rows}
		for b_idx in 0 .. batch {
			x_slice := in_arr[b_idx * cols..(b_idx + 1) * cols]
			y_slice := if q4 {
				matvec_q4_0(packed_weights, rows, cols, x_slice)!
			} else {
				matvec_q8_0(packed_weights, rows, cols, x_slice)!
			}
			out << y_slice
		}
		return vtl.from_array[f32](out, [batch, rows])!
	}
	return error('vtl.nn.inference: matmul expects 1D or 2D input tensor, got rank ${input.rank()}')
}

// matmul_q8_0_tensor multiplies a Q8_0 weight matrix `[rows, cols]` with a 1D `[cols]` or 2D `[batch, cols]` `vtl.Tensor[f32]`.
pub fn matmul_q8_0_tensor(packed_weights []u8, rows int, cols int, input &vtl.Tensor[f32]) !&vtl.Tensor[f32] {
	return matmul_quant_tensor(packed_weights, rows, cols, input, false)
}

// matmul_q4_0_tensor multiplies a Q4_0 weight matrix `[rows, cols]` with a 1D `[cols]` or 2D `[batch, cols]` `vtl.Tensor[f32]`.
pub fn matmul_q4_0_tensor(packed_weights []u8, rows int, cols int, input &vtl.Tensor[f32]) !&vtl.Tensor[f32] {
	return matmul_quant_tensor(packed_weights, rows, cols, input, true)
}

// new_kv_cache allocates a `QuantizedKvCache` with checked `i64` byte counts.
pub fn new_kv_cache(cfg KvCacheConfig) !QuantizedKvCache {
	if cfg.num_layers <= 0 || cfg.num_kv_heads <= 0 || cfg.head_dim <= 0 || cfg.max_seq_len <= 0 {
		return error('vtl.nn.inference: KV cache dimensions must all be positive')
	}
	if cfg.quant != .f32 && (cfg.head_dim % ggml_block_size) != 0 {
		return error('vtl.nn.inference: quantized KV cache head_dim (${cfg.head_dim}) must be a multiple of ${ggml_block_size}')
	}
	row_elems_64 := i64(cfg.num_kv_heads) * i64(cfg.head_dim)
	if row_elems_64 <= 0 || row_elems_64 > i64(max_int) {
		return error('vtl.nn.inference: KV row elements (${row_elems_64}) overflow int')
	}
	row_bytes_64 := match cfg.quant {
		.f32 { row_elems_64 * 4 }
		.q8_0 { (row_elems_64 / i64(ggml_block_size)) * i64(q8_0_block_bytes) }
		.q4_0 { (row_elems_64 / i64(ggml_block_size)) * i64(q4_0_block_bytes) }
	}
	if row_bytes_64 <= 0 || row_bytes_64 > i64(max_int) {
		return error('vtl.nn.inference: KV row bytes (${row_bytes_64}) overflow int')
	}
	kv_limit := i64(512 * 1024 * 1024)
	if i64(cfg.num_layers) > kv_limit / row_bytes_64 {
		return error('vtl.nn.inference: KV cache per-position byte size exceeds 512 MiB safety limit')
	}
	layer_row_bytes := i64(cfg.num_layers) * row_bytes_64
	if i64(cfg.max_seq_len) > kv_limit / layer_row_bytes {
		return error('vtl.nn.inference: KV cache allocation exceeds 512 MiB safety limit')
	}
	row_bytes := int(row_bytes_64)
	total_bytes := int(i64(cfg.max_seq_len) * layer_row_bytes)
	return QuantizedKvCache{
		num_layers:   cfg.num_layers
		num_kv_heads: cfg.num_kv_heads
		head_dim:     cfg.head_dim
		max_seq_len:  cfg.max_seq_len
		quant:        cfg.quant
		row_bytes:    row_bytes
		seq_len:      0
		keys:         []u8{len: total_bytes, init: 0}
		values:       []u8{len: total_bytes, init: 0}
	}
}

fn (c QuantizedKvCache) slot_offset(layer int, pos int) !int {
	if layer < 0 || layer >= c.num_layers {
		return error('vtl.nn.inference: layer ${layer} out of range [0, ${c.num_layers - 1}]')
	}
	if pos < 0 || pos >= c.max_seq_len {
		return error('vtl.nn.inference: position ${pos} out of range [0, ${c.max_seq_len - 1}]')
	}
	return (layer * c.max_seq_len + pos) * c.row_bytes
}

fn encode_f32_bytes(src []f32) []u8 {
	mut out := []u8{len: src.len * 4}
	for i, v in src {
		binary.little_endian_put_u32(mut out[i * 4..(i + 1) * 4], math.f32_bits(v))
	}
	return out
}

fn decode_f32_bytes(src []u8) []f32 {
	n := src.len / 4
	mut out := []f32{len: n}
	for i in 0 .. n {
		out[i] = math.f32_from_bits(binary.little_endian_u32_at(src, i * 4))
	}
	return out
}

// store_kv writes `k_vec` and `v_vec` (length `num_kv_heads * head_dim`) into `(layer, pos)` using the cache's quantization format.
pub fn (mut c QuantizedKvCache) store_kv(layer int, pos int, k_vec []f32, v_vec []f32) ! {
	expected := c.num_kv_heads * c.head_dim
	if k_vec.len != expected || v_vec.len != expected {
		return error('vtl.nn.inference: expected K/V length ${expected}, got k=${k_vec.len}, v=${v_vec.len}')
	}
	off := c.slot_offset(layer, pos)!
	k_bytes := match c.quant {
		.f32 { encode_f32_bytes(k_vec) }
		.q8_0 { quantize_q8_0(k_vec)! }
		.q4_0 { quantize_q4_0(k_vec)! }
	}
	v_bytes := match c.quant {
		.f32 { encode_f32_bytes(v_vec) }
		.q8_0 { quantize_q8_0(v_vec)! }
		.q4_0 { quantize_q4_0(v_vec)! }
	}
	for i in 0 .. c.row_bytes {
		c.keys[off + i] = k_bytes[i]
		c.values[off + i] = v_bytes[i]
	}
	if pos + 1 > c.seq_len {
		c.seq_len = pos + 1
	}
}

// load_k decodes the key vector at `(layer, pos)` back to `[]f32`.
pub fn (c QuantizedKvCache) load_k(layer int, pos int) ![]f32 {
	off := c.slot_offset(layer, pos)!
	slice := c.keys[off..off + c.row_bytes]
	expected := c.num_kv_heads * c.head_dim
	return match c.quant {
		.f32 { decode_f32_bytes(slice) }
		.q8_0 { dequantize_q8_0(slice, expected)! }
		.q4_0 { dequantize_q4_0(slice, expected)! }
	}
}

// load_v decodes the value vector at `(layer, pos)` back to `[]f32`.
pub fn (c QuantizedKvCache) load_v(layer int, pos int) ![]f32 {
	off := c.slot_offset(layer, pos)!
	slice := c.values[off..off + c.row_bytes]
	expected := c.num_kv_heads * c.head_dim
	return match c.quant {
		.f32 { decode_f32_bytes(slice) }
		.q8_0 { dequantize_q8_0(slice, expected)! }
		.q4_0 { dequantize_q4_0(slice, expected)! }
	}
}

// attention_head computes causal scaled dot-product attention for query `q_head` (`[head_dim]`)
// over positions `0..seq_count-1` of `layer`, mapping GQA `head_idx` via `vsl.blas.sdot` and weighted value accumulation.
pub fn (c QuantizedKvCache) attention_head(layer int, q_head []f32, head_idx int, num_q_heads int, seq_count int) ![]f32 {
	if q_head.len != c.head_dim {
		return error('vtl.nn.inference: q_head length ${q_head.len} != head_dim ${c.head_dim}')
	}
	if num_q_heads <= 0 || head_idx < 0 || head_idx >= num_q_heads {
		return error('vtl.nn.inference: invalid query head ${head_idx}/${num_q_heads}')
	}
	if seq_count <= 0 || seq_count > c.max_seq_len {
		return error('vtl.nn.inference: seq_count ${seq_count} out of range [1, ${c.max_seq_len}]')
	}
	kv_head := (head_idx * c.num_kv_heads) / num_q_heads
	kv_start := kv_head * c.head_dim
	inv_sqrt_d := f32(1.0 / math.sqrt(f64(c.head_dim)))

	mut scores := []f32{len: seq_count}
	mut max_score := f32(-1e30)
	for pos in 0 .. seq_count {
		k_full := c.load_k(layer, pos)!
		k_slice := k_full[kv_start..kv_start + c.head_dim]
		s := vsl_blas.sdot(c.head_dim, q_head, 1, k_slice, 1) * inv_sqrt_d
		scores[pos] = s
		if s > max_score {
			max_score = s
		}
	}

	mut sum_exp := f64(0.0)
	for pos in 0 .. seq_count {
		w := math.exp(f64(scores[pos] - max_score))
		scores[pos] = f32(w)
		sum_exp += w
	}
	inv_sum := f32(1.0 / sum_exp)

	mut out := []f32{len: c.head_dim, init: f32(0.0)}
	for pos in 0 .. seq_count {
		v_full := c.load_v(layer, pos)!
		v_slice := v_full[kv_start..kv_start + c.head_dim]
		w := scores[pos] * inv_sum
		for d in 0 .. c.head_dim {
			out[d] += w * v_slice[d]
		}
	}
	return out
}

// memory_bytes returns total allocated K + V storage bytes in `c`.
pub fn (c QuantizedKvCache) memory_bytes() i64 {
	return i64(c.keys.len) + i64(c.values.len)
}
