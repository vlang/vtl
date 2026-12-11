module storage

import vtl

// BufferMetadata is the stable, ABI-friendly description of a buffer view.
pub struct BufferMetadata {
pub:
	shape        []int
	strides      []int
	offset       int
	element_size int
	mutable      bool
}

// BufferView describes a (possibly strided) view over a caller-owned CPU
// buffer. The view never clones the buffer; conversion to a tensor is either
// an explicit copy (to_tensor) or a guarded zero-copy wrap
// (as_borrowed_tensor).
//
// The representation is private so the validation performed by `borrow`
// cannot be bypassed with a struct literal: every live view has matching
// shape/strides ranks, non-negative shapes, positive strides, and
// non-overlapping in-bounds indices. Inspect it through the read-only
// accessors below or `metadata`.
pub struct BufferView[T] {
	data    []T
	shape   []int
	strides []int
	offset  int
	mutable bool
}

// shape returns a copy of the view shape.
pub fn (v &BufferView[T]) shape() []int {
	return v.shape.clone()
}

// strides returns a copy of the view strides.
pub fn (v &BufferView[T]) strides() []int {
	return v.strides.clone()
}

// offset returns the buffer offset of the logical origin.
pub fn (v &BufferView[T]) offset() int {
	return v.offset
}

// is_mutable reports whether the viewed buffer may be mutated.
pub fn (v &BufferView[T]) is_mutable() bool {
	return v.mutable
}

// borrow validates a strided view over `data`. Strides must be positive and
// non-overlapping so that every logical element maps to exactly one physical
// slot; overlapping layouts are rejected rather than silently aliased.
pub fn borrow[T](data []T, shape []int, strides []int, offset int, mutable bool) !BufferView[T] {
	if shape.len != strides.len {
		return error('shape and strides must have the same rank')
	}
	if offset < 0 {
		return error('offset must be non-negative')
	}
	for i, dim in shape {
		if dim < 0 {
			return error('shape dimensions must be non-negative')
		}
		if strides[i] <= 0 {
			return error('strides must be positive')
		}
	}
	count := element_count(shape)!
	mut seen := map[int]bool{}
	for n in 0 .. count {
		idx := offset + logical_offset(shape, strides, n)
		if idx < 0 || idx >= data.len {
			return error('view index ${idx} is outside the buffer of ${data.len} elements')
		}
		if seen[idx] {
			return error('overlapping stride layout maps multiple logical elements to index ${idx}')
		}
		seen[idx] = true
	}
	return BufferView[T]{
		data:    data
		shape:   shape.clone()
		strides: strides.clone()
		offset:  offset
		mutable: mutable
	}
}

// contiguous describes a row-major contiguous view over the whole buffer.
pub fn contiguous[T](data []T, shape []int) !BufferView[T] {
	strides := contiguous_strides(shape)!
	return borrow[T](data, shape, strides, 0, true)
}

// element_count returns the number of logical elements in a shape, rejecting
// shapes whose product is not representable as an int.
pub fn element_count(shape []int) !int {
	// A zero-sized axis makes the shape empty regardless of how large the
	// other dimensions are, so it must be detected before multiplying them.
	for dim in shape {
		if dim < 0 {
			return error('shape dimensions must be non-negative')
		}
	}
	for dim in shape {
		if dim == 0 {
			return 0
		}
	}
	mut count := 1
	for dim in shape {
		if count > max_int / dim {
			return error('shape overflows the representable element count')
		}
		count *= dim
	}
	return count
}

fn logical_offset(shape []int, strides []int, n int) int {
	mut remaining := n
	mut offset := 0
	for i := shape.len - 1; i >= 0; i-- {
		dim := shape[i]
		if dim == 0 {
			continue
		}
		offset += (remaining % dim) * strides[i]
		remaining /= dim
	}
	return offset
}

// metadata returns the ABI-friendly description of the view.
pub fn (v &BufferView[T]) metadata() BufferMetadata {
	return BufferMetadata{
		shape:        v.shape.clone()
		strides:      v.strides.clone()
		offset:       v.offset
		element_size: sizeof(T)
		mutable:      v.mutable
	}
}

// from_metadata validates an ABI metadata record against `data` and returns the
// described view. The element size must match T.
pub fn from_metadata[T](data []T, metadata BufferMetadata) !BufferView[T] {
	if metadata.element_size != int(sizeof(T)) {
		return error('metadata element size ${metadata.element_size} does not match ${sizeof(T)}')
	}
	return borrow[T](data, metadata.shape, metadata.strides, metadata.offset, metadata.mutable)
}

// is_zero_copy_eligible reports whether the view can be wrapped without a
// copy: it must cover the entire buffer, start at offset zero, and be row-major
// contiguous.
pub fn (v &BufferView[T]) is_zero_copy_eligible() bool {
	count := element_count(v.shape) or { return false }
	if v.offset != 0 || v.data.len != count {
		return false
	}
	canonical := contiguous_strides(v.shape) or { return false }
	for i, stride in v.strides {
		if stride != canonical[i] {
			return false
		}
	}
	return true
}

fn contiguous_strides(shape []int) ![]int {
	mut strides := []int{len: shape.len}
	mut acc := 1
	for i := shape.len - 1; i >= 0; i-- {
		if shape[i] < 0 {
			return error('shape dimensions must be non-negative')
		}
		strides[i] = acc
		if i == 0 {
			// The product through axis 0 is the element count, not a stride.
			// element_count already rejects an unrepresentable product.
			break
		}
		if shape[i] == 0 {
			continue
		}
		if acc > max_int / shape[i] {
			return error('shape overflows the representable element count')
		}
		acc *= shape[i]
	}
	return strides
}

// values gathers logical elements in row-major order. This is the copy
// fallback used by to_tensor and is always safe for strided views.
pub fn (v &BufferView[T]) values() []T {
	count := element_count(v.shape) or { return []T{} }
	mut result := []T{len: count}
	for n in 0 .. result.len {
		result[n] = v.data[v.offset + logical_offset(v.shape, v.strides, n)]
	}
	return result
}

// to_tensor copies the logical elements into an owned tensor.
pub fn (v &BufferView[T]) to_tensor() !&vtl.Tensor[T] {
	return vtl.from_array[T](v.values(), v.shape.clone())
}

// as_borrowed_tensor wraps eligible buffers without copying. The caller must
// keep the backing array alive and refrain from mutating it for the tensor's
// lifetime; call to_tensor otherwise. Read-only views are never eligible:
// wrapping one would hand out a mutable Tensor over a buffer declared
// read-only.
pub fn (v &BufferView[T]) as_borrowed_tensor() !&vtl.Tensor[T] {
	if !v.mutable {
		return error('read-only view is not eligible for zero-copy; use to_tensor instead')
	}
	if !v.is_zero_copy_eligible() {
		return error('view is not eligible for zero-copy; use to_tensor instead')
	}
	return &vtl.Tensor[T]{
		data:    from_borrowed[T](v.data)
		memory:  .row_major
		size:    element_count(v.shape)!
		shape:   v.shape.clone()
		strides: v.strides.clone()
	}
}
