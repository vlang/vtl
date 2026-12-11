module internal

import math
import vsl.blas
import vsl.float.float32 as vsl_f32
import vsl.la as vsl_la
import vtl

// RoPEConfig configures Rotary Position Embeddings (RoPE).
@[params]
pub struct RoPEConfig {
pub:
	base            f64 = 10000.0
	position_offset int
	seq_axis        int = -2
	interleaved     bool
}

// SDPAConfig configures tiled scaled dot-product attention.
@[params]
pub struct SDPAConfig {
pub:
	causal   bool
	scale    ?f32
	tile_q   int = 32
	tile_kv  int = 32
	q_offset int
}

// apply_rope applies Rotary Position Embeddings to `input` along `seq_axis`
// and the trailing `head_dim` axis. Supports `f32` and `f64` with configurable
// `base`, `position_offset`, and rotate-half vs interleaved pairing.
pub fn apply_rope[T](input &vtl.Tensor[T], config RoPEConfig) !&vtl.Tensor[T] {
	return rope_transform[T](input, config, false)
}

// apply_rope_backward computes the reverse-mode gradient of RoPE (rotation by -theta).
pub fn apply_rope_backward[T](grad &vtl.Tensor[T], config RoPEConfig) !&vtl.Tensor[T] {
	return rope_transform[T](grad, config, true)
}

@[direct_array_access]
fn rope_transform[T](input &vtl.Tensor[T], config RoPEConfig, inverse bool) !&vtl.Tensor[T] {
	rank := input.rank()
	if rank < 2 {
		return error('apply_rope: input must have rank >= 2, got ${rank}')
	}
	seq_axis := if config.seq_axis < 0 { rank + config.seq_axis } else { config.seq_axis }
	if seq_axis < 0 || seq_axis >= rank - 1 {
		return error('apply_rope: seq_axis ${config.seq_axis} out of range for rank ${rank}')
	}
	head_dim := input.shape[rank - 1]
	if head_dim <= 0 || head_dim % 2 != 0 {
		return error('apply_rope: last dimension head_dim must be positive and even, got ${head_dim}')
	}
	if !math.is_finite(config.base) || config.base <= 0.0 {
		return error('apply_rope: base must be finite and positive')
	}
	if config.position_offset < 0 {
		return error('apply_rope: position_offset must be non-negative')
	}
	seq_len := input.shape[seq_axis]
	if input.size == 0 || seq_len == 0 {
		return input.copy(.row_major)
	}
	half := head_dim / 2
	mut inv_freq := []f64{len: half}
	for i in 0 .. half {
		inv_freq[i] = 1.0 / math.pow(config.base, f64(2 * i) / f64(head_dim))
	}
	mut cos_table := []f64{len: seq_len * half}
	mut sin_table := []f64{len: seq_len * half}
	sign := if inverse { -1.0 } else { 1.0 }
	for s in 0 .. seq_len {
		pos := f64(s + config.position_offset)
		row_off := s * half
		for i in 0 .. half {
			angle := pos * inv_freq[i]
			cos_table[row_off + i] = math.cos(angle)
			sin_table[row_off + i] = sign * math.sin(angle)
		}
	}

	mut outer := 1
	for d in 0 .. seq_axis {
		outer *= input.shape[d]
	}
	mut inner_heads := 1
	for d in seq_axis + 1 .. rank - 1 {
		inner_heads *= input.shape[d]
	}

	src := if input.is_row_major_contiguous() && input.data.data.len == input.size {
		input
	} else {
		input.copy(.row_major)
	}
	mut output := vtl.empty[T](input.shape, memory: .row_major)
	in_data := src.data.data

	$if T is f32 {
		in_f32 := unsafe { []f32(in_data) }
		mut out_f32 := unsafe { []f32(output.data.data) }
		mut cos_f32 := []f32{len: cos_table.len}
		mut sin_f32 := []f32{len: sin_table.len}
		for i in 0 .. cos_table.len {
			cos_f32[i] = f32(cos_table[i])
			sin_f32[i] = f32(sin_table[i])
		}
		for o in 0 .. outer {
			for s in 0 .. seq_len {
				trig_off := s * half
				seq_base := (o * seq_len + s) * inner_heads * head_dim
				for ih in 0 .. inner_heads {
					base := seq_base + ih * head_dim
					if config.interleaved {
						for i in 0 .. half {
							x0 := in_f32[base + 2 * i]
							x1 := in_f32[base + 2 * i + 1]
							c := cos_f32[trig_off + i]
							sn := sin_f32[trig_off + i]
							out_f32[base + 2 * i] = x0 * c - x1 * sn
							out_f32[base + 2 * i + 1] = x1 * c + x0 * sn
						}
					} else {
						for i in 0 .. half {
							x0 := in_f32[base + i]
							x1 := in_f32[base + half + i]
							c := cos_f32[trig_off + i]
							sn := sin_f32[trig_off + i]
							out_f32[base + i] = x0 * c - x1 * sn
							out_f32[base + half + i] = x1 * c + x0 * sn
						}
					}
				}
			}
		}
	} $else {
		for o in 0 .. outer {
			for s in 0 .. seq_len {
				trig_off := s * half
				seq_base := (o * seq_len + s) * inner_heads * head_dim
				for ih in 0 .. inner_heads {
					base := seq_base + ih * head_dim
					if config.interleaved {
						for i in 0 .. half {
							x0 := f64(in_data[base + 2 * i])
							x1 := f64(in_data[base + 2 * i + 1])
							c := cos_table[trig_off + i]
							sn := sin_table[trig_off + i]
							output.data.data[base + 2 * i] = vtl.cast[T](x0 * c - x1 * sn)
							output.data.data[base + 2 * i + 1] = vtl.cast[T](x1 * c + x0 * sn)
						}
					} else {
						for i in 0 .. half {
							x0 := f64(in_data[base + i])
							x1 := f64(in_data[base + half + i])
							c := cos_table[trig_off + i]
							sn := sin_table[trig_off + i]
							output.data.data[base + i] = vtl.cast[T](x0 * c - x1 * sn)
							output.data.data[base + half + i] = vtl.cast[T](x1 * c + x0 * sn)
						}
					}
				}
			}
		}
	}
	return output
}

// SwiGLUForwardCache holds intermediate projections needed by SwiGLU backward.
pub struct SwiGLUForwardCache[T] {
pub:
	output   &vtl.Tensor[T] = unsafe { nil }
	gate_pre &vtl.Tensor[T] = unsafe { nil }
	up_val   &vtl.Tensor[T] = unsafe { nil }
}

// swiglu_forward computes `down(silu(gate(x)) * up(x))` using BLAS GEMM on
// flattened `[rows, embed_dim]` views.
@[direct_array_access]
pub fn swiglu_forward[T](input &vtl.Tensor[T], w_gate &vtl.Tensor[T], w_up &vtl.Tensor[T], w_down &vtl.Tensor[T], b_gate &vtl.Tensor[T], b_up &vtl.Tensor[T], b_down &vtl.Tensor[T]) !SwiGLUForwardCache[T] {
	if input.rank() < 2 {
		return error('swiglu: input must have rank >= 2')
	}
	embed_dim := input.shape[input.rank() - 1]
	if w_gate.rank() != 2 || w_up.rank() != 2 || w_down.rank() != 2 {
		return error('swiglu: weights must be rank-2 matrices')
	}
	hidden_dim := w_gate.shape[0]
	if w_gate.shape[1] != embed_dim || w_up.shape[0] != hidden_dim || w_up.shape[1] != embed_dim
		|| w_down.shape[0] != embed_dim || w_down.shape[1] != hidden_dim {
		return error('swiglu: incompatible projection weight shapes')
	}
	rows := if embed_dim == 0 { 0 } else { input.size / embed_dim }
	out_shape := input.shape.clone()
	if rows == 0 || embed_dim == 0 || hidden_dim == 0 {
		return SwiGLUForwardCache[T]{
			output:   vtl.zeros[T](out_shape)
			gate_pre: vtl.zeros[T]([rows, hidden_dim])
			up_val:   vtl.zeros[T]([rows, hidden_dim])
		}
	}

	x_2d := swiglu_contiguous_2d[T](input, rows, embed_dim)
	wg := swiglu_contiguous_2d[T](w_gate, hidden_dim, embed_dim)
	wu := swiglu_contiguous_2d[T](w_up, hidden_dim, embed_dim)
	wd := swiglu_contiguous_2d[T](w_down, embed_dim, hidden_dim)

	mut gate_pre := vtl.empty[T]([rows, hidden_dim], memory: .row_major)
	mut up_val := vtl.empty[T]([rows, hidden_dim], memory: .row_major)
	mut hidden := vtl.empty[T]([rows, hidden_dim], memory: .row_major)
	mut out := vtl.empty[T](out_shape, memory: .row_major)

	matmul_nt_blas[T](x_2d.data.data, wg.data.data, rows, hidden_dim, embed_dim, mut
		gate_pre.data.data)
	matmul_nt_blas[T](x_2d.data.data, wu.data.data, rows, hidden_dim, embed_dim, mut
		up_val.data.data)

	if b_gate != unsafe { nil } {
		add_row_bias[T](mut gate_pre.data.data, b_gate, rows, hidden_dim)
	}
	if b_up != unsafe { nil } {
		add_row_bias[T](mut up_val.data.data, b_up, rows, hidden_dim)
	}

	$if T is f32 {
		g_arr := unsafe { []f32(gate_pre.data.data) }
		u_arr := unsafe { []f32(up_val.data.data) }
		mut h_arr := unsafe { []f32(hidden.data.data) }
		for i in 0 .. rows * hidden_dim {
			gv := g_arr[i]
			sig := f32(stable_sigmoid(f64(gv)))
			h_arr[i] = (gv * sig) * u_arr[i]
		}
	} $else {
		for i in 0 .. rows * hidden_dim {
			gv := f64(gate_pre.data.data[i])
			sig := stable_sigmoid(gv)
			hidden.data.data[i] = vtl.cast[T]((gv * sig) * f64(up_val.data.data[i]))
		}
	}

	matmul_nt_blas[T](hidden.data.data, wd.data.data, rows, embed_dim, hidden_dim, mut
		out.data.data)
	if b_down != unsafe { nil } {
		add_row_bias[T](mut out.data.data, b_down, rows, embed_dim)
	}

	return SwiGLUForwardCache[T]{
		output:   out
		gate_pre: gate_pre
		up_val:   up_val
	}
}

// swiglu_backward computes gradients for `[input, w_gate, w_up, w_down]` (and
// optional biases `[b_gate, b_up, b_down]` when `has_bias` is true).
@[direct_array_access]
pub fn swiglu_backward[T](grad_out &vtl.Tensor[T], input &vtl.Tensor[T], w_gate &vtl.Tensor[T], w_up &vtl.Tensor[T], w_down &vtl.Tensor[T], gate_pre &vtl.Tensor[T], up_val &vtl.Tensor[T], has_bias bool) ![]&vtl.Tensor[T] {
	embed_dim := input.shape[input.rank() - 1]
	hidden_dim := w_gate.shape[0]
	rows := if embed_dim == 0 { 0 } else { input.size / embed_dim }

	dy := swiglu_contiguous_2d[T](grad_out, rows, embed_dim)
	x_2d := swiglu_contiguous_2d[T](input, rows, embed_dim)
	wg := swiglu_contiguous_2d[T](w_gate, hidden_dim, embed_dim)
	wu := swiglu_contiguous_2d[T](w_up, hidden_dim, embed_dim)
	wd := swiglu_contiguous_2d[T](w_down, embed_dim, hidden_dim)

	mut hidden := []T{len: rows * hidden_dim}
	mut dh := []T{len: rows * hidden_dim}
	mut dg := []T{len: rows * hidden_dim}
	mut du := []T{len: rows * hidden_dim}

	// dh = dy @ w_down   ([rows, embed_dim] @ [embed_dim, hidden_dim])
	matmul_nn_blas[T](dy.data.data, wd.data.data, rows, hidden_dim, embed_dim, mut dh)

	$if T is f32 {
		g_arr := unsafe { []f32(gate_pre.data.data) }
		u_arr := unsafe { []f32(up_val.data.data) }
		dh_arr := unsafe { []f32(dh) }
		mut h_arr := unsafe { []f32(hidden) }
		mut dg_arr := unsafe { []f32(dg) }
		mut du_arr := unsafe { []f32(du) }
		for i in 0 .. rows * hidden_dim {
			gv := f64(g_arr[i])
			sig := stable_sigmoid(gv)
			silu_g := gv * sig
			dsilu_g := sig * (1.0 + gv * (1.0 - sig))
			dhv := f64(dh_arr[i])
			h_arr[i] = f32(silu_g * f64(u_arr[i]))
			du_arr[i] = f32(dhv * silu_g)
			dg_arr[i] = f32(dhv * f64(u_arr[i]) * dsilu_g)
		}
	} $else {
		for i in 0 .. rows * hidden_dim {
			gv := f64(gate_pre.data.data[i])
			sig := stable_sigmoid(gv)
			silu_g := gv * sig
			dsilu_g := sig * (1.0 + gv * (1.0 - sig))
			dhv := f64(dh[i])
			uv := f64(up_val.data.data[i])
			hidden[i] = vtl.cast[T](silu_g * uv)
			du[i] = vtl.cast[T](dhv * silu_g)
			dg[i] = vtl.cast[T](dhv * uv * dsilu_g)
		}
	}

	mut d_input := vtl.empty[T](input.shape, memory: .row_major)
	mut d_wg := vtl.empty[T](w_gate.shape, memory: .row_major)
	mut d_wu := vtl.empty[T](w_up.shape, memory: .row_major)
	mut d_wd := vtl.empty[T](w_down.shape, memory: .row_major)

	// d_wd = dy^T @ hidden  ([embed_dim, rows] @ [rows, hidden_dim])
	matmul_tn_blas[T](dy.data.data, hidden, embed_dim, hidden_dim, rows, mut d_wd.data.data)
	// d_wg = dg^T @ x       ([hidden_dim, rows] @ [rows, embed_dim])
	matmul_tn_blas[T](dg, x_2d.data.data, hidden_dim, embed_dim, rows, mut d_wg.data.data)
	// d_wu = du^T @ x
	matmul_tn_blas[T](du, x_2d.data.data, hidden_dim, embed_dim, rows, mut d_wu.data.data)
	// d_input = dg @ w_gate + du @ w_up
	matmul_nn_blas[T](dg, wg.data.data, rows, embed_dim, hidden_dim, mut d_input.data.data)
	matmul_nn_acc_blas[T](du, wu.data.data, rows, embed_dim, hidden_dim, mut d_input.data.data)

	mut result := [d_input, d_wg, d_wu, d_wd]
	if has_bias {
		mut d_bg := vtl.zeros[T]([1, hidden_dim])
		mut d_bu := vtl.zeros[T]([1, hidden_dim])
		mut d_bd := vtl.zeros[T]([1, embed_dim])
		reduce_rows_sum[T](dg, rows, hidden_dim, mut d_bg.data.data)
		reduce_rows_sum[T](du, rows, hidden_dim, mut d_bu.data.data)
		reduce_rows_sum[T](dy.data.data, rows, embed_dim, mut d_bd.data.data)
		result << d_bg
		result << d_bu
		result << d_bd
	}
	return result
}

fn swiglu_contiguous_2d[T](t &vtl.Tensor[T], rows int, cols int) &vtl.Tensor[T] {
	if t.is_row_major_contiguous() && t.data.data.len == t.size {
		return t
	}
	return t.copy(.row_major)
}

@[direct_array_access]
fn add_row_bias[T](mut data []T, bias &vtl.Tensor[T], rows int, cols int) {
	b := if bias.is_row_major_contiguous() && bias.data.data.len == bias.size {
		bias.data.data
	} else {
		bias.to_array()
	}
	for r in 0 .. rows {
		off := r * cols
		for c in 0 .. cols {
			data[off + c] += b[c]
		}
	}
}

@[direct_array_access]
fn reduce_rows_sum[T](data []T, rows int, cols int, mut out []T) {
	for r in 0 .. rows {
		off := r * cols
		for c in 0 .. cols {
			out[c] += data[off + c]
		}
	}
}

fn matmul_nt_blas[T](a []T, b []T, m int, n int, k int, mut c []T) {
	$if T is f32 {
		a32 := unsafe { []f32(a) }
		b32 := unsafe { []f32(b) }
		mut c32 := unsafe { []f32(c) }
		blas.sgemm(.no_trans, .trans, m, n, k, f32(1.0), a32, k, b32, k, f32(0.0), mut c32, n)
	} $else {
		a64 := to_f64_slice[T](a)
		b64 := to_f64_slice[T](b)
		mut c64 := []f64{len: m * n}
		blas.dgemm(.no_trans, .trans, m, n, k, 1.0, a64, k, b64, k, 0.0, mut c64, n)
		for i in 0 .. m * n {
			c[i] = vtl.cast[T](c64[i])
		}
	}
}

fn matmul_nn_blas[T](a []T, b []T, m int, n int, k int, mut c []T) {
	$if T is f32 {
		a32 := unsafe { []f32(a) }
		b32 := unsafe { []f32(b) }
		mut c32 := unsafe { []f32(c) }
		blas.sgemm(.no_trans, .no_trans, m, n, k, f32(1.0), a32, k, b32, n, f32(0.0), mut c32,
			n)
	} $else {
		a64 := to_f64_slice[T](a)
		b64 := to_f64_slice[T](b)
		mut dm := vsl_la.Matrix.new[f64](m, n)
		mam := vsl_la.Matrix.raw(m, k, a64)
		mbm := vsl_la.Matrix.raw(k, n, b64)
		vsl_la.matrix_matrix_mul(mut dm, 1.0, mam, mbm)
		for i in 0 .. m * n {
			c[i] = vtl.cast[T](dm.data[i])
		}
	}
}

fn matmul_nn_acc_blas[T](a []T, b []T, m int, n int, k int, mut c []T) {
	$if T is f32 {
		a32 := unsafe { []f32(a) }
		b32 := unsafe { []f32(b) }
		mut c32 := unsafe { []f32(c) }
		blas.sgemm(.no_trans, .no_trans, m, n, k, f32(1.0), a32, k, b32, n, f32(1.0), mut c32,
			n)
	} $else {
		a64 := to_f64_slice[T](a)
		b64 := to_f64_slice[T](b)
		mut c64 := []f64{len: m * n}
		for i in 0 .. m * n {
			c64[i] = f64(c[i])
		}
		blas.dgemm(.no_trans, .no_trans, m, n, k, 1.0, a64, k, b64, n, 1.0, mut c64, n)
		for i in 0 .. m * n {
			c[i] = vtl.cast[T](c64[i])
		}
	}
}

fn matmul_tn_blas[T](a []T, b []T, m int, n int, k int, mut c []T) {
	$if T is f32 {
		a32 := unsafe { []f32(a) }
		b32 := unsafe { []f32(b) }
		mut c32 := unsafe { []f32(c) }
		blas.sgemm(.trans, .no_trans, m, n, k, f32(1.0), a32, m, b32, n, f32(0.0), mut c32, n)
	} $else {
		a64 := to_f64_slice[T](a)
		b64 := to_f64_slice[T](b)
		mut c64 := []f64{len: m * n}
		blas.dgemm(.trans, .no_trans, m, n, k, 1.0, a64, m, b64, n, 0.0, mut c64, n)
		for i in 0 .. m * n {
			c[i] = vtl.cast[T](c64[i])
		}
	}
}

fn to_f64_slice[T](a []T) []f64 {
	$if T is f64 {
		return unsafe { []f64(a) }
	}
	mut out := []f64{len: a.len}
	for i, v in a {
		out[i] = f64(v)
	}
	return out
}

// tiled_sdpa_f32 computes exact scaled dot-product attention in Br x Bc tiles using
// online log-sum-exp rescaling (O(Br * Bc + Br * D) working memory instead of
// materializing an S x S score matrix). Supports causal masking, GQA
// (`num_heads % num_kv_heads == 0`), and `q_offset` for incremental KV-cache decoding.
@[direct_array_access]
pub fn tiled_sdpa_f32(q &vtl.Tensor[f32], k &vtl.Tensor[f32], v &vtl.Tensor[f32], config SDPAConfig) !&vtl.Tensor[f32] {
	if q.rank() != 4 || k.rank() != 4 || v.rank() != 4 {
		return error('tiled_sdpa_f32: q, k, v must be rank-4 [batch, heads, seq, head_dim]')
	}
	batch := q.shape[0]
	num_heads := q.shape[1]
	seq_q := q.shape[2]
	head_dim := q.shape[3]
	num_kv_heads := k.shape[1]
	seq_kv := k.shape[2]
	if batch <= 0 || num_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0 || seq_q < 0 || seq_kv < 0 {
		return error('tiled_sdpa_f32: invalid tensor dimensions')
	}
	if k.shape[0] != batch || v.shape[0] != batch || v.shape[1] != num_kv_heads
		|| v.shape[2] != seq_kv || k.shape[3] != head_dim || v.shape[3] != head_dim {
		return error('tiled_sdpa_f32: mismatched q/k/v shapes (${q.shape}, ${k.shape}, ${v.shape})')
	}
	if num_heads % num_kv_heads != 0 {
		return error('tiled_sdpa_f32: num_heads (${num_heads}) must be divisible by num_kv_heads (${num_kv_heads})')
	}
	if config.tile_q <= 0 || config.tile_kv <= 0 || config.q_offset < 0 {
		return error('tiled_sdpa_f32: tile sizes must be positive and q_offset non-negative')
	}
	if seq_q == 0 || seq_kv == 0 {
		return vtl.zeros[f32]([batch, num_heads, seq_q, head_dim])
	}

	scale_val := config.scale or { f32(1.0 / math.sqrt(f64(head_dim))) }
	kv_group := num_heads / num_kv_heads

	q_src := if q.is_row_major_contiguous() && q.data.data.len == q.size {
		q
	} else {
		q.copy(.row_major)
	}
	k_src := if k.strides.len == 4 && k.strides[3] == 1 && k.strides[2] == head_dim
		&& k.strides[0] >= 0 && k.strides[1] >= 0 && k.data.data.len >= k.size {
		k
	} else {
		k.copy(.row_major)
	}
	v_src := if v.strides.len == 4 && v.strides[3] == 1 && v.strides[2] == head_dim
		&& v.strides[0] >= 0 && v.strides[1] >= 0 && v.data.data.len >= v.size {
		v
	} else {
		v.copy(.row_major)
	}

	q_data := q_src.data.data
	k_data := k_src.data.data
	v_data := v_src.data.data
	q_stride_b := q_src.strides[0]
	q_stride_h := q_src.strides[1]
	k_stride_b := k_src.strides[0]
	k_stride_h := k_src.strides[1]
	v_stride_b := v_src.strides[0]
	v_stride_h := v_src.strides[1]

	mut output := vtl.empty[f32]([batch, num_heads, seq_q, head_dim], memory: .row_major)

	br := if config.tile_q < seq_q { config.tile_q } else { seq_q }
	bc := if config.tile_kv < seq_kv { config.tile_kv } else { seq_kv }
	mut m_i := []f32{len: br}
	mut l_i := []f32{len: br}
	mut o_acc := []f32{len: br * head_dim}
	mut s_tile := []f32{len: br * bc}
	mut p_tile := []f32{len: br * bc}
	kv_elem_stride := head_dim

	for b in 0 .. batch {
		for h in 0 .. num_heads {
			kv_h := h / kv_group
			q_head_base := b * q_stride_b + h * q_stride_h
			k_head_base := b * k_stride_b + kv_h * k_stride_h
			v_head_base := b * v_stride_b + kv_h * v_stride_h
			out_head_base := (b * num_heads + h) * seq_q * head_dim

			mut q_start := 0
			for q_start < seq_q {
				br_len := if br < seq_q - q_start { br } else { seq_q - q_start }
				for r in 0 .. br_len {
					m_i[r] = f32(-1e38)
					l_i[r] = 0.0
				}
				for idx in 0 .. br_len * head_dim {
					o_acc[idx] = 0.0
				}

				q_off := q_head_base + q_start * head_dim
				q_block := q_data[q_off..q_off + br_len * head_dim]
				kv_limit := if config.causal {
					cand := config.q_offset + q_start + br_len
					if cand < seq_kv { cand } else { seq_kv }
				} else {
					seq_kv
				}

				mut kv_start := 0
				for kv_start < kv_limit {
					bc_len := if bc < kv_limit - kv_start { bc } else { kv_limit - kv_start }
					k_off := k_head_base + kv_start * kv_elem_stride
					v_off := v_head_base + kv_start * kv_elem_stride
					k_block := k_data[k_off..k_off + bc_len * head_dim]
					v_block := v_data[v_off..v_off + bc_len * head_dim]

					// S_tile = Q_block @ K_block^T * scale
					blas.sgemm(.no_trans, .trans, br_len, bc_len, head_dim, scale_val, q_block,
						head_dim, k_block, head_dim, f32(0.0), mut s_tile, bc_len)

					for r in 0 .. br_len {
						row_off := r * bc_len
						valid_cols := if config.causal {
							q_pos := config.q_offset + q_start + r
							allowed := q_pos - kv_start + 1
							if allowed < 0 {
								0
							} else if allowed < bc_len {
								allowed
							} else {
								bc_len
							}
						} else {
							bc_len
						}
						if valid_cols <= 0 {
							for c in 0 .. bc_len {
								p_tile[row_off + c] = 0.0
							}
							continue
						}

						mut m_ij := s_tile[row_off]
						for c in 1 .. valid_cols {
							val := s_tile[row_off + c]
							if val > m_ij {
								m_ij = val
							}
						}
						prev_l := l_i[r]
						m_new := if prev_l == 0.0 || m_ij > m_i[r] { m_ij } else { m_i[r] }
						alpha := if prev_l == 0.0 {
							f32(0.0)
						} else {
							f32(math.exp(f64(m_i[r] - m_new)))
						}

						if valid_cols > 16 {
							for c in 0 .. valid_cols {
								p_tile[row_off + c] = s_tile[row_off + c] - m_new
							}
							vsl_f32.exp_unitary_to(mut p_tile[row_off..row_off + valid_cols],
								p_tile[row_off..row_off + valid_cols])
						} else {
							for c in 0 .. valid_cols {
								p_tile[row_off + c] = f32(math.exp(f64(s_tile[row_off + c] - m_new)))
							}
						}
						mut l_ij := f32(0.0)
						for c in 0 .. valid_cols {
							l_ij += p_tile[row_off + c]
						}
						for c in valid_cols .. bc_len {
							p_tile[row_off + c] = 0.0
						}

						if prev_l != 0.0 {
							o_row_off := r * head_dim
							for d in 0 .. head_dim {
								o_acc[o_row_off + d] *= alpha
							}
						}
						l_i[r] = prev_l * alpha + l_ij
						m_i[r] = m_new
					}

					// O_acc += P_tile @ V_block
					blas.sgemm(.no_trans, .no_trans, br_len, head_dim, bc_len, f32(1.0), p_tile,
						bc_len, v_block, head_dim, f32(1.0), mut o_acc, head_dim)

					kv_start += bc
				}

				for r in 0 .. br_len {
					denom := l_i[r]
					inv_l := if denom > 0.0 { f32(1.0) / denom } else { f32(0.0) }
					src_off := r * head_dim
					dst_off := out_head_base + (q_start + r) * head_dim
					for d in 0 .. head_dim {
						output.data.data[dst_off + d] = o_acc[src_off + d] * inv_l
					}
				}
				q_start += br
			}
		}
	}
	return output
}
