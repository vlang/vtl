module creation

import vtl

// CreationContract records the dtype and device options of a public creation
// API. Dtype remains a generic type argument; there is no runtime dtype option.
pub struct CreationContract {
pub:
	api    string
	device string
	memory string
	detail string
}

// contracts lists the supported creation API surface and its options.
pub fn contracts() []CreationContract {
	detail := 'dtype is selected by the generic type argument; no runtime dtype option'
	return [
		CreationContract{'zeros', 'cpu', 'row_major or col_major', detail}
		CreationContract{'ones', 'cpu', 'row_major or col_major', detail}
		CreationContract{'full', 'cpu', 'row_major or col_major', detail}
		CreationContract{'empty', 'cpu', 'row_major or col_major', detail}
		CreationContract{'arange', 'cpu', 'row_major or col_major', detail}
		CreationContract{'from_array', 'cpu', 'row_major or col_major', '${detail}; copies the input array'},
	]
}

// validate_device accepts the only creation device available today. Backend
// tensors must be created through their backend APIs, never by a silent
// fallback from a creation routine.
pub fn validate_device(device string) ! {
	if device != 'cpu' {
		return error('creation: device ${device} is not available for tensor creation; use cpu or a backend-specific API')
	}
}

// validate_shape checks dimensions for creation routines. Zero-sized
// dimensions and scalar rank are allowed; negative dimensions are not.
pub fn validate_shape(shape []int) ! {
	for dim in shape {
		if dim < 0 {
			return error('creation: shape dimensions must be non-negative')
		}
	}
}

// zeros_on creates a zero-filled tensor after validating shape and device.
pub fn zeros_on[T](shape []int, device string) !&vtl.Tensor[T] {
	validate_device(device)!
	validate_shape(shape)!
	return vtl.zeros[T](shape, vtl.TensorData{})
}

// ones_on creates a one-filled tensor after validating shape and device.
pub fn ones_on[T](shape []int, device string) !&vtl.Tensor[T] {
	validate_device(device)!
	validate_shape(shape)!
	return vtl.ones[T](shape, vtl.TensorData{})
}

// full_on creates a filled tensor after validating shape and device.
pub fn full_on[T](shape []int, value T, device string) !&vtl.Tensor[T] {
	validate_device(device)!
	validate_shape(shape)!
	return vtl.full[T](shape, value, vtl.TensorData{})
}
