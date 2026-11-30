module vtl

import vtl.storage

// BufferView is a validated view over a caller-owned CPU buffer. The view and
// its validation live in vtl.storage; this alias keeps buffer construction
// discoverable from the root namespace, like numpy.frombuffer.
pub type BufferView[T] = storage.BufferView[T]

// BufferMetadata is the ABI-friendly description of a BufferView.
pub type BufferMetadata = storage.BufferMetadata

// from_borrowed validates a strided CPU buffer and wraps it in a zero-copy
// tensor. The caller must keep the backing array alive and must not mutate it
// while the tensor is in use. For a copy, build a view with storage.borrow or
// storage.contiguous and call its to_tensor method.
pub fn from_borrowed[T](data []T, shape []int, strides []int, offset int, mutable bool) !&Tensor[T] {
	view := storage.borrow[T](data, shape, strides, offset, mutable)!
	return view.as_borrowed_tensor()
}
