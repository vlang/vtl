module layers

import vtl
import vtl.nn.internal
import vtl.storage

// SDPAConfig configures tiled scaled dot-product attention (`tiled_sdpa_f32`).
@[params]
pub struct SDPAConfig {
pub:
	causal   bool
	scale    ?f32
	tile_q   int = 32
	tile_kv  int = 32
	q_offset int
}

// tiled_sdpa_f32 computes exact scaled dot-product attention in `Br x Bc` tiles
// using online log-sum-exp rescaling (`O(Br * Bc + Br * D)` working memory
// instead of materializing an `S x S` score matrix). Supports causal masking,
// GQA (`num_heads % num_kv_heads == 0`), and `q_offset` for incremental decoding.
pub fn tiled_sdpa_f32(q &vtl.Tensor[f32], k &vtl.Tensor[f32], v &vtl.Tensor[f32], config SDPAConfig) !&vtl.Tensor[f32] {
	return internal.tiled_sdpa_f32(q, k, v, internal.SDPAConfig{
		causal:   config.causal
		scale:    config.scale
		tile_q:   config.tile_q
		tile_kv:  config.tile_kv
		q_offset: config.q_offset
	})
}

// KVCache pre-allocates `[batch, num_kv_heads, max_seq_len, head_dim]` buffers
// for incremental autoregressive decoding (`llama.v`-ready) with zero-copy
// active sequence views.
pub struct KVCache[T] {
pub:
	batch_size   int
	num_kv_heads int
	max_seq_len  int
	head_dim     int
mut:
	current_len int
	k_buf       []T
	v_buf       []T
}

// new_kv_cache allocates an empty pre-sized `KVCache[T]`.
pub fn new_kv_cache[T](batch_size int, num_kv_heads int, max_seq_len int, head_dim int) !&KVCache[T] {
	if batch_size <= 0 || num_kv_heads <= 0 || max_seq_len <= 0 || head_dim <= 0 {
		return error('new_kv_cache: all cache dimensions must be positive')
	}
	mut total := batch_size
	for dim in [num_kv_heads, max_seq_len, head_dim] {
		if total > max_int / dim {
			return error('new_kv_cache: cache size overflows int')
		}
		total *= dim
	}
	return &KVCache[T]{
		batch_size:   batch_size
		num_kv_heads: num_kv_heads
		max_seq_len:  max_seq_len
		head_dim:     head_dim
		current_len:  0
		k_buf:        []T{len: total}
		v_buf:        []T{len: total}
	}
}

// seq_len returns the number of cached sequence positions currently populated.
pub fn (c &KVCache[T]) seq_len() int {
	return c.current_len
}

// reset clears the active sequence length to 0 without reallocating buffers.
pub fn (mut c KVCache[T]) reset() {
	c.current_len = 0
}

// keys returns a zero-copy view of the cached keys `[batch, num_kv_heads, seq_len, head_dim]`.
pub fn (c &KVCache[T]) keys() !&vtl.Tensor[T] {
	return c.view_buffer(c.k_buf)
}

// values returns a zero-copy view of the cached values `[batch, num_kv_heads, seq_len, head_dim]`.
pub fn (c &KVCache[T]) values() !&vtl.Tensor[T] {
	return c.view_buffer(c.v_buf)
}

// append_kv appends `[batch, num_kv_heads, new_tokens, head_dim]` key/value
// tensors to the cache and returns updated zero-copy views `(keys, values)`.
@[direct_array_access]
pub fn (mut c KVCache[T]) append_kv(k_new &vtl.Tensor[T], v_new &vtl.Tensor[T]) !(&vtl.Tensor[T], &vtl.Tensor[T]) {
	if k_new.rank() != 4 || v_new.rank() != 4 {
		return error('KVCache.append_kv: k_new and v_new must be rank-4 [batch, kv_heads, seq, head_dim]')
	}
	if k_new.shape != v_new.shape {
		return error('KVCache.append_kv: k_new shape ${k_new.shape} != v_new shape ${v_new.shape}')
	}
	if k_new.shape[0] != c.batch_size || k_new.shape[1] != c.num_kv_heads
		|| k_new.shape[3] != c.head_dim {
		return error('KVCache.append_kv: shape ${k_new.shape} incompatible with cache [${c.batch_size}, ${c.num_kv_heads}, ${c.max_seq_len}, ${c.head_dim}]')
	}
	new_tokens := k_new.shape[2]
	if new_tokens < 0 || c.current_len + new_tokens > c.max_seq_len {
		return error('KVCache.append_kv: capacity exceeded (${c.current_len} + ${new_tokens} > ${c.max_seq_len})')
	}
	if new_tokens > 0 {
		copy_into_kv_buffer[T](k_new, c.batch_size, c.num_kv_heads, c.max_seq_len, c.head_dim,
			c.current_len, new_tokens, mut c.k_buf)
		copy_into_kv_buffer[T](v_new, c.batch_size, c.num_kv_heads, c.max_seq_len, c.head_dim,
			c.current_len, new_tokens, mut c.v_buf)
		c.current_len += new_tokens
	}
	return c.keys()!, c.values()!
}

fn (c &KVCache[T]) view_buffer(buf []T) !&vtl.Tensor[T] {
	if c.current_len == 0 {
		return vtl.zeros[T]([c.batch_size, c.num_kv_heads, 0, c.head_dim])
	}
	shape := [c.batch_size, c.num_kv_heads, c.current_len, c.head_dim]
	strides := [c.num_kv_heads * c.max_seq_len * c.head_dim, c.max_seq_len * c.head_dim, c.head_dim,
		1]
	return &vtl.Tensor[T]{
		data:    storage.from_borrowed(buf)
		memory:  .row_major
		size:    c.batch_size * c.num_kv_heads * c.current_len * c.head_dim
		shape:   shape
		strides: strides
	}
}

@[direct_array_access]
fn copy_into_kv_buffer[T](src &vtl.Tensor[T], batch_size int, num_kv_heads int, max_seq_len int, head_dim int, offset int, new_tokens int, mut dst []T) {
	chunk := new_tokens * head_dim
	if src.is_row_major_contiguous() && src.data.data.len == src.size {
		src_data := src.data.data
		for b in 0 .. batch_size {
			for h in 0 .. num_kv_heads {
				src_off := (b * num_kv_heads + h) * chunk
				dst_off := ((b * num_kv_heads + h) * max_seq_len + offset) * head_dim
				for i in 0 .. chunk {
					dst[dst_off + i] = src_data[src_off + i]
				}
			}
		}
		return
	}
	for b in 0 .. batch_size {
		for h in 0 .. num_kv_heads {
			dst_head_base := ((b * num_kv_heads + h) * max_seq_len + offset) * head_dim
			for s in 0 .. new_tokens {
				for d in 0 .. head_dim {
					dst[dst_head_base + s * head_dim + d] = src.get([b, h, s, d])
				}
			}
		}
	}
}
