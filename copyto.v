module vtl

// copyto copies values from `src` into `dst`, broadcasting `src` to the shape
// of `dst`. When a boolean `where` mask is supplied, only masked positions are
// written. This matches NumPy's `numpy.copyto` for same-dtype tensors.
pub fn copyto[T](mut dst &Tensor[T], src &Tensor[T], where ?&Tensor[bool]) ! {
	// Normalize excess leading singleton source dimensions, matching NumPy:
	// a source shaped [1, 3] may broadcast to a destination shaped [3].
	mut shape := src.shape.clone()
	mut strides := src.strides.clone()
	for shape.len > dst.shape.len && shape.len > 0 && shape[0] == 1 {
		shape.delete(0)
		strides.delete(0)
	}
	src_view := &Tensor[T]{
		data:    src.data
		shape:   shape
		size:    src.size
		strides: strides
	}
	broadcast := src_view.broadcast_to(dst.shape)!
	// Snapshot the source when it shares storage with the destination, so
	// in-place writes do not corrupt not-yet-read values.
	mut source := broadcast
	if tensor_shares_storage[T, T](dst, src) {
		source = broadcast.clone()
	}
	if mask := where {
		bmask := mask.broadcast_to(dst.shape)!
		for i in 0 .. dst.size {
			if bmask.get_nth(i) {
				dst.set_nth(i, source.get_nth(i))
			}
		}
		return
	}
	for i in 0 .. dst.size {
		dst.set_nth(i, source.get_nth(i))
	}
}
