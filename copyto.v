module vtl

// copyto copies values from `src` into `dst`, broadcasting `src` to the shape
// of `dst`. When a boolean `where` mask is supplied, only masked positions are
// written. This matches NumPy's `numpy.copyto` for same-dtype tensors.
pub fn copyto[T](mut dst &Tensor[T], src &Tensor[T], where ?&Tensor[bool]) ! {
	broadcast := src.broadcast_to(dst.shape)!
	if mask := where {
		bmask := mask.broadcast_to(dst.shape)!
		for i in 0 .. dst.size {
			if bmask.get_nth(i) {
				dst.set_nth(i, broadcast.get_nth(i))
			}
		}
		return
	}
	for i in 0 .. dst.size {
		dst.set_nth(i, broadcast.get_nth(i))
	}
}
