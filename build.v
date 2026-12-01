module vtl

import vtl.storage

// TensorData configures the memory layout used by tensor creation functions.
// The element type is selected through the function's generic type argument.
@[params]
pub struct TensorData {
pub:
	memory MemoryFormat = .row_major
}

// from_array takes a one-dimensional array of T values and coerces it into an
// arbitrary shape. It returns an error when the shape does not fit the values.
// Values are interpreted in the selected memory order.
pub fn from_array[T](arr []T, shape []int, params TensorData) !&Tensor[T] {
	size := size_from_shape(shape)
	if size != arr.len {
		return error('Bad shape for array, shape [${arr.len}] cannot fit into shape ${shape}')
	}
	data_storage := storage.from_array[T](arr)
	if shape.len == 0 {
		return &Tensor[T]{
			memory:  params.memory
			strides: [1]
			shape:   []
			size:    size
			data:    data_storage
		}
	}
	sh := shape.clone()
	strides := strides_from_shape(sh, params.memory)
	return &Tensor[T]{
		shape:   sh
		strides: strides
		memory:  params.memory
		size:    size
		data:    data_storage
	}
}

// tensor allocates a Tensor filled with the given value and shape.
pub fn tensor[T](init T, shape []int, params TensorData) &Tensor[T] {
	if shape.len == 0 {
		data_storage := storage.storage[T](1, 0, init)
		return &Tensor[T]{
			memory:  params.memory
			strides: [1]
			shape:   []
			size:    1
			data:    data_storage
		}
	}
	strides := strides_from_shape(shape, params.memory)
	size := size_from_shape(shape)
	data_storage := storage.storage[T](size, 0, init)
	return &Tensor[T]{
		shape:   shape.clone()
		memory:  params.memory
		strides: strides
		size:    size
		data:    data_storage
	}
}

// empty_uninitialized_float allocates writable f32/f64 storage without clearing it.
// Callers must initialize every element before exposing or reading the tensor.

fn empty_uninitialized_float[T](shape []int, params TensorData) &Tensor[T] {
	$if T is f32 || T is f64 {
		size := size_from_shape(shape)
		mut values := []T{cap: size}
		unsafe {
			values.len = size
		}
		return &Tensor[T]{
			shape:   shape.clone()
			strides: strides_from_shape(shape, params.memory)
			memory:  params.memory
			size:    size
			data:    &storage.CpuStorage[T]{
				data: values
			}
		}
	} $else {
		panic('empty_uninitialized_float supports only f32 and f64')
	}
}

// tensor_like_overwrite is tensor_like for callers that overwrite every element
// before the tensor is exposed. Plain numeric element types skip the zero fill:
// the buffer is still an ordinary GC-managed V array, and V allocates arrays of
// pointer-free elements as no-scan memory, so the collector never scans it.
// Other element types (bool, strings, structs) keep the zeroed tensor_like path.
fn tensor_like_overwrite[T](t &Tensor[T]) &Tensor[T] {
	$if T is $int || T is $float {
		len := t.data.data.len
		mut values := []T{cap: len}
		unsafe {
			values.len = len
		}
		return &Tensor[T]{
			shape:   t.shape.clone()
			strides: t.strides.clone()
			memory:  t.memory
			size:    t.size
			data:    &storage.CpuStorage[T]{
				data: values
			}
		}
	} $else {
		return tensor_like[T](t)
	}
}

// tensor_like returns a new tensor created with similar storage properties
// as the Tensor t
pub fn tensor_like[T](t &Tensor[T]) &Tensor[T] {
	data_storage := t.data.like[T]()
	return &Tensor[T]{
		shape:   t.shape.clone()
		strides: t.strides.clone()
		memory:  t.memory
		size:    t.size
		data:    data_storage
	}
}

// tensor_like_with_shape returns a new tensor created with similar storage properties
// as the Tensor `t` with a given shape
pub fn tensor_like_with_shape[T](t &Tensor[T], shape []int) &Tensor[T] {
	strides := strides_from_shape(shape, t.memory)
	size := size_from_shape(shape)
	data_storage := t.data.like_with_len[T](size)
	return &Tensor[T]{
		shape:   shape.clone()
		strides: strides
		memory:  t.memory
		size:    size
		data:    data_storage
	}
}

// tensor_like_with_shape_and_strides returns a new tensor created with similar storage properties
// as the Tensor `t` with a given shape and strides
fn tensor_like_with_shape_and_strides[T](t &Tensor[T], shape []int, strides []int) &Tensor[T] {
	size := size_from_shape(shape)
	data_storage := t.data.like_with_len[T](size)
	return &Tensor[T]{
		shape:   shape.clone()
		strides: strides.clone()
		memory:  t.memory
		size:    size
		data:    data_storage
	}
}
