module layers

import math
import rand
import vtl
import vtl.autograd

fn naive_sdpa_reference(q &vtl.Tensor[f32], k &vtl.Tensor[f32], v &vtl.Tensor[f32], causal bool, q_offset int) !&vtl.Tensor[f32] {
	batch := q.shape[0]
	num_heads := q.shape[1]
	seq_q := q.shape[2]
	head_dim := q.shape[3]
	num_kv_heads := k.shape[1]
	seq_kv := k.shape[2]
	kv_group := num_heads / num_kv_heads
	scale := 1.0 / math.sqrt(f64(head_dim))
	mut out := vtl.zeros[f32]([batch, num_heads, seq_q, head_dim])
	for b in 0 .. batch {
		for h in 0 .. num_heads {
			kv_h := h / kv_group
			for i in 0 .. seq_q {
				q_pos := q_offset + i
				mut scores := []f64{len: seq_kv}
				mut max_score := f64(-1e300)
				mut valid_count := 0
				for j in 0 .. seq_kv {
					if causal && j > q_pos {
						scores[j] = math.inf(-1)
						continue
					}
					mut dot := 0.0
					for d in 0 .. head_dim {
						dot += f64(q.get([b, h, i, d])) * f64(k.get([b, kv_h, j, d]))
					}
					s := dot * scale
					scores[j] = s
					if valid_count == 0 || s > max_score {
						max_score = s
					}
					valid_count++
				}
				if valid_count == 0 {
					continue
				}
				mut weights := []f64{len: seq_kv}
				mut sum_exp := 0.0
				for j in 0 .. seq_kv {
					if causal && j > q_pos {
						continue
					}
					e := math.exp(scores[j] - max_score)
					weights[j] = e
					sum_exp += e
				}
				for d in 0 .. head_dim {
					mut acc := 0.0
					for j in 0 .. seq_kv {
						if weights[j] != 0.0 {
							acc += (weights[j] / sum_exp) * f64(v.get([b, kv_h, j, d]))
						}
					}
					out.set([b, h, i, d], f32(acc))
				}
			}
		}
	}
	return out
}

fn test_rope_incremental_offset_matches_full_sequence() ! {
	mut vals := []f32{len: 1 * 2 * 6 * 8}
	for i in 0 .. vals.len {
		vals[i] = f32((i * 17) % 29 - 14) / 10.0
	}
	full := vtl.from_array(vals, [1, 2, 6, 8])!
	full_roped := apply_rope[f32](full, base: 500000.0)!

	// Slice token positions 4..6 and apply RoPE with position_offset: 4.
	mut tail_vals := []f32{len: 1 * 2 * 2 * 8}
	for h in 0 .. 2 {
		for s in 0 .. 2 {
			for d in 0 .. 8 {
				tail_vals[((0 * 2 + h) * 2 + s) * 8 + d] = full.get([0, h, 4 + s, d])
			}
		}
	}
	tail := vtl.from_array(tail_vals, [1, 2, 2, 8])!
	tail_roped := apply_rope[f32](tail, base: 500000.0, position_offset: 4)!
	for h in 0 .. 2 {
		for s in 0 .. 2 {
			for d in 0 .. 8 {
				diff := math.abs(f64(full_roped.get([0, h, 4 + s, d]) - tail_roped.get([
					0,
					h,
					s,
					d,
				])))
				assert diff < 1e-6
			}
		}
	}
}

fn test_rope_layer_autograd_grad_check() ! {
	ctx32 := autograd.ctx[f32]()
	layer32 := new_rope_layer[f32](4, base: 10000.0, position_offset: 2)!
	mut x32 := ctx32.variable(vtl.from_array([f32(0.4), -0.2, 0.7, 0.1, -0.5, 0.3, 0.8, -0.6, 0.2,
		0.9, -0.3, 0.5], [1, 1, 3, 4])!)
	ok32 := autograd.grad_check[f32](mut x32, fn [layer32] (v &autograd.Variable[f32]) !&autograd.Variable[f32] {
		return layer32.forward(v)
	}, 1e-3, 1e-4)!
	assert ok32

	ctx64 := autograd.ctx[f64]()
	layer64 := new_rope_layer[f64](4, base: 10000.0, position_offset: 1, interleaved: true)!
	mut x64 := ctx64.variable(vtl.from_array([0.4, -0.2, 0.7, 0.1, -0.5, 0.3, 0.8, -0.6], [
		1,
		2,
		4,
	])!)
	ok64 := autograd.grad_check[f64](mut x64, fn [layer64] (v &autograd.Variable[f64]) !&autograd.Variable[f64] {
		return layer64.forward(v)
	}, 1e-6, 1e-6)!
	assert ok64
}

fn test_swiglu_forward_and_grad_check() ! {
	rand.seed([u32(42), 1337])
	ctx64 := autograd.ctx[f64]()
	layer := new_swiglu_layer[f64](ctx64, 3, 4, bias: true)
	mut x := ctx64.variable(vtl.from_array([0.2, -0.5, 0.7, -0.3, 0.4, 0.1], [2, 3])!)
	// Verify forward matches explicit down(silu(gate(x)) * up(x)).
	out := layer.forward(x)!
	for r in 0 .. 2 {
		mut h := []f64{len: 4}
		for k in 0 .. 4 {
			mut g := layer.b_gate.value.get([0, k])
			mut u := layer.b_up.value.get([0, k])
			for j in 0 .. 3 {
				xv := x.value.get([r, j])
				g += xv * layer.w_gate.value.get([k, j])
				u += xv * layer.w_up.value.get([k, j])
			}
			silu_g := g / (1.0 + math.exp(-g))
			h[k] = silu_g * u
		}
		for o in 0 .. 3 {
			mut expected := layer.b_down.value.get([0, o])
			for k in 0 .. 4 {
				expected += h[k] * layer.w_down.value.get([o, k])
			}
			assert math.abs(out.value.get([r, o]) - expected) < 1e-12
		}
	}
	ctx64.nodes.clear()

	ok_x := autograd.grad_check[f64](mut x, fn [layer] (v &autograd.Variable[f64]) !&autograd.Variable[f64] {
		return layer.forward(v)
	}, 1e-6, 1e-6)!
	assert ok_x

	x_const := ctx64.variable(vtl.from_array([0.2, -0.5, 0.7, -0.3, 0.4, 0.1], [2, 3])!,
		requires_grad: false
	)
	mut wg := layer.w_gate
	ok_wg := autograd.grad_check[f64](mut wg, fn [layer, x_const] (_ &autograd.Variable[f64]) !&autograd.Variable[f64] {
		return layer.forward(x_const)
	}, 1e-6, 1e-6)!
	assert ok_wg

	ctx32 := autograd.ctx[f32]()
	layer32 := new_swiglu_layer[f32](ctx32, 3, 4)
	mut x32 := ctx32.variable(vtl.from_array([f32(0.2), -0.5, 0.7, -0.3, 0.4, 0.1], [
		1,
		2,
		3,
	])!)
	ok32 := autograd.grad_check[f32](mut x32, fn [layer32] (v &autograd.Variable[f32]) !&autograd.Variable[f32] {
		return layer32.forward(v)
	}, 1e-3, 1e-3)!
	assert ok32
}

fn make_det_tensor(shape []int, seed int) !&vtl.Tensor[f32] {
	mut total := 1
	for d in shape {
		total *= d
	}
	mut vals := []f32{len: total}
	for i in 0 .. total {
		vals[i] = f32(((i * 31 + seed * 17) % 47) - 23) / 19.0
	}
	return vtl.from_array(vals, shape)
}

fn test_tiled_sdpa_f32_non_causal_causal_and_gqa_parity() ! {
	// Non-causal GQA (num_heads=6, num_kv_heads=2, non-multiple seq lengths)
	q_nc := make_det_tensor([2, 6, 45, 16], 1)!
	k_nc := make_det_tensor([2, 2, 53, 16], 2)!
	v_nc := make_det_tensor([2, 2, 53, 16], 3)!
	out_nc := tiled_sdpa_f32(q_nc, k_nc, v_nc, causal: false, tile_q: 16, tile_kv: 16)!
	ref_nc := naive_sdpa_reference(q_nc, k_nc, v_nc, false, 0)!
	assert out_nc.shape == ref_nc.shape
	for i in 0 .. out_nc.size {
		assert math.abs(f64(out_nc.get_nth(i) - ref_nc.get_nth(i))) <= 1e-5
	}

	// Causal GQA (num_heads=8, num_kv_heads=2, seq=67, asymmetric tile sizes)
	q_c := make_det_tensor([1, 8, 67, 32], 4)!
	k_c := make_det_tensor([1, 2, 67, 32], 5)!
	v_c := make_det_tensor([1, 2, 67, 32], 6)!
	out_c := tiled_sdpa_f32(q_c, k_c, v_c, causal: true, tile_q: 16, tile_kv: 24)!
	ref_c := naive_sdpa_reference(q_c, k_c, v_c, true, 0)!
	assert out_c.shape == ref_c.shape
	for i in 0 .. out_c.size {
		assert math.abs(f64(out_c.get_nth(i) - ref_c.get_nth(i))) <= 1e-5
	}
}

fn test_kv_cache_incremental_decoding_matches_full_causal_sdpa() ! {
	batch := 1
	num_heads := 4
	num_kv_heads := 2
	total_seq := 12
	head_dim := 8
	q_full := apply_rope[f32](make_det_tensor([batch, num_heads, total_seq, head_dim], 11)!,
		position_offset: 0
	)!
	k_full := apply_rope[f32](make_det_tensor([batch, num_kv_heads, total_seq, head_dim], 12)!,
		position_offset: 0
	)!
	v_full := make_det_tensor([batch, num_kv_heads, total_seq, head_dim], 13)!

	full_out := tiled_sdpa_f32(q_full, k_full, v_full, causal: true, tile_q: 4, tile_kv: 4)!

	mut cache := new_kv_cache[f32](batch, num_kv_heads, 16, head_dim)!
	assert cache.seq_len() == 0

	// Prefill first 5 tokens, then decode remaining 7 tokens one by one.
	q_pre := slice_seq(q_full, 0, 5)!
	k_pre := slice_seq(k_full, 0, 5)!
	v_pre := slice_seq(v_full, 0, 5)!
	k_cached, v_cached := cache.append_kv(k_pre, v_pre)!
	assert cache.seq_len() == 5
	pre_out := tiled_sdpa_f32(q_pre, k_cached, v_cached, causal: true, q_offset: 0)!
	for h in 0 .. num_heads {
		for s in 0 .. 5 {
			for d in 0 .. head_dim {
				assert math.abs(f64(pre_out.get([0, h, s, d]) - full_out.get([0, h, s, d]))) <= 1e-5
			}
		}
	}

	for pos in 5 .. total_seq {
		q_step := slice_seq(q_full, pos, pos + 1)!
		k_step := slice_seq(k_full, pos, pos + 1)!
		v_step := slice_seq(v_full, pos, pos + 1)!
		kc, vc := cache.append_kv(k_step, v_step)!
		assert cache.seq_len() == pos + 1
		step_out := tiled_sdpa_f32(q_step, kc, vc, causal: true, q_offset: pos)!
		for h in 0 .. num_heads {
			for d in 0 .. head_dim {
				assert math.abs(f64(step_out.get([0, h, 0, d]) - full_out.get([0, h, pos, d]))) <= 1e-5
			}
		}
	}

	cache.reset()
	assert cache.seq_len() == 0
}

fn slice_seq(t &vtl.Tensor[f32], start int, stop int) !&vtl.Tensor[f32] {
	b := t.shape[0]
	h := t.shape[1]
	d := t.shape[3]
	len := stop - start
	mut vals := []f32{len: b * h * len * d}
	for bi in 0 .. b {
		for hi in 0 .. h {
			for s in 0 .. len {
				for di in 0 .. d {
					vals[((bi * h + hi) * len + s) * d + di] = t.get([bi, hi, start + s, di])
				}
			}
		}
	}
	return vtl.from_array(vals, [b, h, len, d])
}
