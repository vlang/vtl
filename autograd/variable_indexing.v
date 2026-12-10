module autograd

import vtl

// take gathers values along an axis and tracks the inverse scatter in
// backprop. Negative axes and indices count from the end.
pub fn (v &Variable[T]) take(indices []int, axis int) !&Variable[T] {
	return v.take_with_mode(indices, axis, .raise)
}

// take_with_mode gathers values using NumPy's raise, wrap, or clip index mode
// and tracks gradients by scattering them to the normalized source indices.
pub fn (v &Variable[T]) take_with_mode(indices []int, axis int, mode vtl.TakeMode) !&Variable[T] {
	rank := v.value.rank()
	axis_index := if axis < 0 { axis + rank } else { axis }
	if axis_index < 0 || axis_index >= rank {
		return error('take axis ${axis} is out of range for rank ${rank}')
	}
	axis_size := v.value.shape[axis_index]
	axis_coordinates := []int{len: axis_size, init: index}
	coordinates := vtl.from_array[int](axis_coordinates, [axis_size])!
	normalized := coordinates.take_with_mode(indices, 0, mode)!
	mut index_shape := []int{len: rank, init: 1}
	index_shape[axis_index] = indices.len
	index_tensor := normalized.reshape(index_shape)!
	return v.take_along_axis(index_tensor, axis)
}

// take_nd gathers values along an axis using a multidimensional index tensor
// and accumulates gradients for repeated normalized indices.
pub fn (v &Variable[T]) take_nd(indices &vtl.Tensor[int], axis int) !&Variable[T] {
	return v.take_nd_with_mode(indices, axis, .raise)
}

// take_nd_with_mode gathers with NumPy's raise, wrap, or clip index handling
// and tracks the inverse scatter in backpropagation.
pub fn (v &Variable[T]) take_nd_with_mode(indices &vtl.Tensor[int], axis int, mode vtl.TakeMode) !&Variable[T] {
	rank := v.value.rank()
	axis_index := if axis < 0 { axis + rank } else { axis }
	if axis_index < 0 || axis_index >= rank {
		return error('take_nd axis ${axis} is out of range for rank ${rank}')
	}
	value := v.value.take_nd_with_mode[T](indices, axis_index, mode)!
	mut result := variable[T](v.context, value, requires_grad: v.requires_grad)
	if v.requires_grad {
		axis_size := v.value.shape[axis_index]
		mut normalized_values := []int{len: indices.size}
		for position in 0 .. indices.size {
			selected := indices.get_nth[int](position)
			normalized_values[position] = normalize_take_nd_index(selected, axis_size, mode)
		}
		normalized := vtl.from_array[int](normalized_values, indices.shape)!
		gate := &TakeNDGate[T]{
			indices:     normalized
			input_shape: v.value.shape.clone()
			axis:        axis_index
			index_rank:  indices.rank()
		}
		register[T]('TakeND', voidptr(gate), take_nd_backward_dispatch[T], result, [v])!
	}
	return result
}

fn normalize_take_nd_index(index int, size int, mode vtl.TakeMode) int {
	return match mode {
		.raise {
			if index < 0 { index + size } else { index }
		}
		.wrap {
			wrapped_index := index % size
			if wrapped_index < 0 { wrapped_index + size } else { wrapped_index }
		}
		.clip {
			if index < 0 {
				0
			} else if index >= size {
				size - 1
			} else {
				index
			}
		}
	}
}

struct TakeNDGate[T] {
	indices     &vtl.Tensor[int]
	input_shape []int
	axis        int
	index_rank  int
}

fn (g &TakeNDGate[T]) backward(gradient &vtl.Tensor[T]) ![]&vtl.Tensor[T] {
	mut input_gradient := vtl.zeros[T](g.input_shape)
	mut input_index := []int{len: g.input_shape.len}
	for flat_index in 0 .. gradient.size {
		output_index := gradient.nth_index(flat_index)
		index_index := output_index[g.axis..g.axis + g.index_rank]
		for dimension in 0 .. g.axis {
			input_index[dimension] = output_index[dimension]
		}
		input_index[g.axis] = g.indices.get(index_index)
		for input_axis in g.axis + 1 .. g.input_shape.len {
			output_axis := g.axis + g.index_rank + input_axis - g.axis - 1
			input_index[input_axis] = output_index[output_axis]
		}
		input_gradient.set(input_index, input_gradient.get(input_index) + gradient.get(output_index))
	}
	return [input_gradient]
}

fn take_nd_backward_dispatch[T](gate voidptr, payload voidptr) ![]voidptr {
	typed_gate := unsafe { &TakeNDGate[T](gate) }
	typed_payload := unsafe { &Payload[T](payload) }
	tensors := typed_gate.backward(typed_payload.variable.grad)!
	return tensor_ptrs_to_voidptrs[T](tensors)
}

// take_flat gathers from row-major logical flattening and accumulates gradients
// for repeated flat indices.
pub fn (v &Variable[T]) take_flat(indices &vtl.Tensor[int]) !&Variable[T] {
	return v.take_flat_with_mode(indices, .raise)
}

// take_flat_with_mode gathers from logical row-major order using NumPy's
// raise, wrap, or clip mode and tracks the inverse scatter in backpropagation.
pub fn (v &Variable[T]) take_flat_with_mode(indices &vtl.Tensor[int], mode vtl.TakeMode) !&Variable[T] {
	value := v.value.take_flat_with_mode[T](indices, mode)!
	mut result := variable[T](v.context, value, requires_grad: v.requires_grad)
	if v.requires_grad {
		mut normalized_values := []int{len: indices.size}
		for position in 0 .. indices.size {
			selected := indices.get_nth[int](position)
			normalized_values[position] = normalize_take_nd_index(selected, v.value.size, mode)
		}
		normalized := vtl.from_array[int](normalized_values, indices.shape)!
		gate := &TakeFlatGate[T]{
			indices:     normalized
			input_shape: v.value.shape.clone()
		}
		register[T]('TakeFlat', voidptr(gate), take_flat_backward_dispatch[T], result, [v])!
	}
	return result
}

struct TakeFlatGate[T] {
	indices     &vtl.Tensor[int]
	input_shape []int
}

fn (g &TakeFlatGate[T]) backward(gradient &vtl.Tensor[T]) ![]&vtl.Tensor[T] {
	mut input_gradient := vtl.zeros[T](g.input_shape)
	mut input_index := []int{len: g.input_shape.len}
	for flat_index in 0 .. gradient.size {
		output_index := gradient.nth_index(flat_index)
		selected := g.indices.get(output_index)
		mut remaining := selected
		for dimension := g.input_shape.len - 1; dimension >= 0; dimension-- {
			input_index[dimension] = remaining % g.input_shape[dimension]
			remaining /= g.input_shape[dimension]
		}
		input_gradient.set(input_index, input_gradient.get(input_index) + gradient.get(output_index))
	}
	return [input_gradient]
}

fn take_flat_backward_dispatch[T](gate voidptr, payload voidptr) ![]voidptr {
	typed_gate := unsafe { &TakeFlatGate[T](gate) }
	typed_payload := unsafe { &Payload[T](payload) }
	tensors := typed_gate.backward(typed_payload.variable.grad)!
	return tensor_ptrs_to_voidptrs[T](tensors)
}

// boolean_index selects values under a leading-dimension mask and propagates
// gradients back to the selected source coordinates.
pub fn (v &Variable[T]) boolean_index(mask &vtl.Tensor[bool]) !&Variable[T] {
	value := vtl.boolean_index[T](v.value, mask)!
	mut result := variable[T](v.context, value, requires_grad: v.requires_grad)
	if v.requires_grad {
		gate := &BooleanIndexGate[T]{
			coordinates: vtl.nonzero[bool](mask)!
			input_shape: v.value.shape.clone()
			mask_rank:   mask.rank()
		}
		register[T]('BooleanIndex', voidptr(gate), boolean_index_backward_dispatch[T], result, [v])!
	}
	return result
}

struct BooleanIndexGate[T] {
	coordinates []&vtl.Tensor[int]
	input_shape []int
	mask_rank   int
}

fn (g &BooleanIndexGate[T]) backward(gradient &vtl.Tensor[T]) ![]&vtl.Tensor[T] {
	mut input_gradient := vtl.zeros[T](g.input_shape)
	mut input_index := []int{len: g.input_shape.len}
	for flat_index in 0 .. gradient.size {
		output_index := gradient.nth_index(flat_index)
		selected_position := output_index[0]
		for axis in 0 .. g.mask_rank {
			input_index[axis] = g.coordinates[axis].get_nth(selected_position)
		}
		for input_axis in g.mask_rank .. g.input_shape.len {
			input_index[input_axis] = output_index[input_axis - g.mask_rank + 1]
		}
		input_gradient.set(input_index, input_gradient.get(input_index) + gradient.get(output_index))
	}
	return [input_gradient]
}

fn boolean_index_backward_dispatch[T](gate voidptr, payload voidptr) ![]voidptr {
	typed_gate := unsafe { &BooleanIndexGate[T](gate) }
	typed_payload := unsafe { &Payload[T](payload) }
	tensors := typed_gate.backward(typed_payload.variable.grad)!
	return tensor_ptrs_to_voidptrs[T](tensors)
}

// mixed_index applies Tensor mixed indexing and scatters gradients back to the
// selected logical source positions. Repeated coordinates accumulate gradients.
pub fn (v &Variable[T]) mixed_index(indices []vtl.TensorIndex) !&Variable[T] {
	value := vtl.mixed_index[T](v.value, indices)!
	mut result := variable[T](v.context, value, requires_grad: v.requires_grad)
	if v.requires_grad {
		flat_indices := []int{len: v.value.size, init: index}
		logical_indices := vtl.from_array[int](flat_indices, v.value.shape)!
		selected_indices := vtl.mixed_index[int](logical_indices, indices)!
		gate := &MixedIndexGate[T]{
			input_indices: selected_indices.to_array()
			input_shape:   v.value.shape.clone()
		}
		register[T]('MixedIndex', voidptr(gate), mixed_index_backward_dispatch[T], result, [v])!
	}
	return result
}

struct MixedIndexGate[T] {
	input_indices []int
	input_shape   []int
}

fn (g &MixedIndexGate[T]) backward(gradient &vtl.Tensor[T]) ![]&vtl.Tensor[T] {
	mut input_gradient := vtl.zeros[T](g.input_shape)
	for output_index, input_index in g.input_indices {
		input_gradient.set_nth[T](input_index, input_gradient.get_nth[T](input_index) +
			gradient.get_nth[T](output_index))
	}
	return [input_gradient]
}

fn mixed_index_backward_dispatch[T](gate voidptr, payload voidptr) ![]voidptr {
	typed_gate := unsafe { &MixedIndexGate[T](gate) }
	typed_payload := unsafe { &Payload[T](payload) }
	tensors := typed_gate.backward(typed_payload.variable.grad)!
	return tensor_ptrs_to_voidptrs[T](tensors)
}

// masked_select selects broadcast-mask values in row-major logical order and
// scatters gradients back to their source coordinates.
pub fn (v &Variable[T]) masked_select(mask &vtl.Tensor[bool]) !&Variable[T] {
	value := v.value.masked_select[T](mask)!
	mut result := variable[T](v.context, value, requires_grad: v.requires_grad)
	if v.requires_grad {
		gate := &MaskedSelectGate[T]{
			selected_flat_indices: masked_flat_indices(mask, v.value.shape)!
			input_shape:           v.value.shape.clone()
		}
		register[T]('MaskedSelect', voidptr(gate), masked_select_backward_dispatch[T], result, [v])!
	}
	return result
}

struct MaskedSelectGate[T] {
	selected_flat_indices []int
	input_shape           []int
}

fn (g &MaskedSelectGate[T]) backward(gradient &vtl.Tensor[T]) ![]&vtl.Tensor[T] {
	mut input_gradient := vtl.zeros[T](g.input_shape)
	for selected_position, flat_index in g.selected_flat_indices {
		input_index := take_flat_coordinate(flat_index, g.input_shape)
		input_gradient.set(input_index, gradient.get_nth[T](selected_position))
	}
	return [input_gradient]
}

fn masked_select_backward_dispatch[T](gate voidptr, payload voidptr) ![]voidptr {
	typed_gate := unsafe { &MaskedSelectGate[T](gate) }
	typed_payload := unsafe { &Payload[T](payload) }
	tensors := typed_gate.backward(typed_payload.variable.grad)!
	return tensor_ptrs_to_voidptrs[T](tensors)
}

// masked_fill replaces mask-selected values and blocks their input gradients.
pub fn (v &Variable[T]) masked_fill(mask &vtl.Tensor[bool], value T) !&Variable[T] {
	result_value := v.value.masked_fill[T](mask, value)!
	mut result := variable[T](v.context, result_value, requires_grad: v.requires_grad)
	if v.requires_grad {
		gate := &MaskedFillGate[T]{
			selected_flat_indices: masked_flat_indices(mask, v.value.shape)!
			input_shape:           v.value.shape.clone()
		}
		register[T]('MaskedFill', voidptr(gate), masked_fill_backward_dispatch[T], result, [v])!
	}
	return result
}

struct MaskedFillGate[T] {
	selected_flat_indices []int
	input_shape           []int
}

fn (g &MaskedFillGate[T]) backward(gradient &vtl.Tensor[T]) ![]&vtl.Tensor[T] {
	mut input_gradient := gradient.copy(.row_major)
	for flat_index in g.selected_flat_indices {
		input_index := take_flat_coordinate(flat_index, g.input_shape)
		input_gradient.set(input_index, vtl.cast[T](0))
	}
	return [input_gradient]
}

fn masked_fill_backward_dispatch[T](gate voidptr, payload voidptr) ![]voidptr {
	typed_gate := unsafe { &MaskedFillGate[T](gate) }
	typed_payload := unsafe { &Payload[T](payload) }
	tensors := typed_gate.backward(typed_payload.variable.grad)!
	return tensor_ptrs_to_voidptrs[T](tensors)
}

// masked_scatter copies source values to broadcast-mask positions and tracks
// gradients for the original input and the source prefix used in the forward pass.
pub fn (v &Variable[T]) masked_scatter(mask &vtl.Tensor[bool], source &Variable[T]) !&Variable[T] {
	value := v.value.masked_scatter[T](mask, source.value)!
	needs_grad := v.requires_grad || source.requires_grad
	mut result := variable[T](v.context, value, requires_grad: needs_grad)
	if needs_grad {
		gate := &MaskedScatterGate[T]{
			selected_flat_indices: masked_flat_indices(mask, v.value.shape)!
			source_shape:          source.value.shape.clone()
			source_size:           source.value.size
		}
		register[T]('MaskedScatter', voidptr(gate), masked_scatter_backward_dispatch[T], result, [
			v,
			source,
		])!
	}
	return result
}

struct MaskedScatterGate[T] {
	selected_flat_indices []int
	source_shape          []int
	source_size           int
}

fn (g &MaskedScatterGate[T]) backward(gradient &vtl.Tensor[T]) ![]&vtl.Tensor[T] {
	mut input_gradient := gradient.copy(.row_major)
	mut source_gradient_values := []T{len: g.source_size}
	for source_position, flat_index in g.selected_flat_indices {
		input_gradient.set_nth[T](flat_index, vtl.cast[T](0))
		source_gradient_values[source_position] = gradient.get_nth[T](flat_index)
	}
	source_gradient := vtl.from_array[T](source_gradient_values, g.source_shape)!
	return [input_gradient, source_gradient]
}

fn masked_scatter_backward_dispatch[T](gate voidptr, payload voidptr) ![]voidptr {
	typed_gate := unsafe { &MaskedScatterGate[T](gate) }
	typed_payload := unsafe { &Payload[T](payload) }
	tensors := typed_gate.backward(typed_payload.variable.grad)!
	return tensor_ptrs_to_voidptrs[T](tensors)
}

fn masked_flat_indices(mask &vtl.Tensor[bool], shape []int) ![]int {
	broadcast_mask := mask.broadcast_to(shape)!
	mut selected := []int{}
	for flat_index in 0 .. broadcast_mask.size {
		if broadcast_mask.get_nth[bool](flat_index) {
			selected << flat_index
		}
	}
	return selected
}

fn take_flat_coordinate(flat_index int, shape []int) []int {
	mut coordinate := []int{len: shape.len}
	mut remaining := flat_index
	for dimension := shape.len - 1; dimension >= 0; dimension-- {
		coordinate[dimension] = remaining % shape[dimension]
		remaining /= shape[dimension]
	}
	return coordinate
}

// take_along_axis gathers values and tracks the inverse scatter in backprop.
// Repeated indices accumulate their gradients; non-axis broadcast dimensions
// are reduced into the corresponding source coordinates.
pub fn (v &Variable[T]) take_along_axis(indices &vtl.Tensor[int], axis int) !&Variable[T] {
	value := v.value.take_along_axis[T](indices, axis)!
	mut result := variable[T](v.context, value, requires_grad: v.requires_grad)
	if v.requires_grad {
		axis_index := if axis < 0 { axis + v.value.rank() } else { axis }
		saved_indices := indices.copy(.row_major)
		gate := &TakeAlongAxisGate[T]{
			indices:     saved_indices
			input_shape: v.value.shape.clone()
			axis:        axis_index
		}
		register[T]('TakeAlongAxis', voidptr(gate), take_along_axis_backward_dispatch[T], result,
			[v])!
	}
	return result
}

struct TakeAlongAxisGate[T] {
	indices     &vtl.Tensor[int]
	input_shape []int
	axis        int
}

fn (g &TakeAlongAxisGate[T]) backward(gradient &vtl.Tensor[T]) ![]&vtl.Tensor[T] {
	mut input_gradient := vtl.zeros[T](g.input_shape)
	mut input_index := []int{len: gradient.rank()}
	mut index_index := []int{len: gradient.rank()}
	for flat_index in 0 .. gradient.size {
		output_index := gradient.nth_index(flat_index)
		for dimension in 0 .. gradient.rank() {
			input_index[dimension] = if dimension != g.axis && g.input_shape[dimension] == 1 {
				0
			} else {
				output_index[dimension]
			}
			index_index[dimension] = if g.indices.shape[dimension] == 1 {
				0
			} else {
				output_index[dimension]
			}
		}
		selected := g.indices.get(index_index)
		input_index[g.axis] = if selected < 0 {
			selected + g.input_shape[g.axis]
		} else {
			selected
		}
		input_gradient.set(input_index, input_gradient.get(input_index) + gradient.get(output_index))
	}
	return [input_gradient]
}

fn take_along_axis_backward_dispatch[T](gate voidptr, payload voidptr) ![]voidptr {
	typed_gate := unsafe { &TakeAlongAxisGate[T](gate) }
	typed_payload := unsafe { &Payload[T](payload) }
	tensors := typed_gate.backward(typed_payload.variable.grad)!
	return tensor_ptrs_to_voidptrs[T](tensors)
}

// scatter_add adds updates at indexed positions and tracks gradients for both
// the source tensor and update values.
pub fn (v &Variable[T]) scatter_add(indices &vtl.Tensor[int], updates &Variable[T], axis int) !&Variable[T] {
	mut value := v.value.copy(.row_major)
	value.scatter_add[T](indices, updates.value, axis)!
	needs_grad := v.requires_grad || updates.requires_grad
	mut result := variable[T](v.context, value, requires_grad: needs_grad)
	if needs_grad {
		axis_index := if axis < 0 { axis + v.value.rank() } else { axis }
		gate := &ScatterAddGate[T]{
			indices: indices.copy(.row_major)
			axis:    axis_index
		}
		register[T]('ScatterAdd', voidptr(gate), scatter_add_backward_dispatch[T], result, [
			v,
			updates,
		])!
	}
	return result
}

struct ScatterAddGate[T] {
	indices &vtl.Tensor[int]
	axis    int
}

fn (g &ScatterAddGate[T]) backward(gradient &vtl.Tensor[T]) ![]&vtl.Tensor[T] {
	return [gradient.copy(.row_major), gradient.take_along_axis[T](g.indices, g.axis)!]
}

fn scatter_add_backward_dispatch[T](gate voidptr, payload voidptr) ![]voidptr {
	typed_gate := unsafe { &ScatterAddGate[T](gate) }
	typed_payload := unsafe { &Payload[T](payload) }
	tensors := typed_gate.backward(typed_payload.variable.grad)!
	return tensor_ptrs_to_voidptrs[T](tensors)
}

// put_along_axis writes updates into a copy and tracks gradients. When multiple
// updates target the same position, only the last update receives its gradient.
pub fn (v &Variable[T]) put_along_axis(indices &vtl.Tensor[int], updates &Variable[T], axis int) !&Variable[T] {
	mut value := v.value.copy(.row_major)
	value.put_along_axis[T](indices, updates.value, axis)!
	needs_grad := v.requires_grad || updates.requires_grad
	mut result := variable[T](v.context, value, requires_grad: needs_grad)
	if needs_grad {
		axis_index := if axis < 0 { axis + v.value.rank() } else { axis }
		gate := &PutAlongAxisGate[T]{
			indices:     indices.copy(.row_major)
			input_shape: v.value.shape.clone()
			axis:        axis_index
		}
		register[T]('PutAlongAxis', voidptr(gate), put_along_axis_backward_dispatch[T], result,
			[v, updates])!
	}
	return result
}

struct PutAlongAxisGate[T] {
	indices     &vtl.Tensor[int]
	input_shape []int
	axis        int
}

fn (g &PutAlongAxisGate[T]) backward(gradient &vtl.Tensor[T]) ![]&vtl.Tensor[T] {
	mut input_gradient := gradient.copy(.row_major)
	mut last_update_by_destination := map[int]int{}
	mut destinations := []int{len: g.indices.size}
	for update_position in 0 .. g.indices.size {
		mut destination_index := g.indices.nth_index(update_position)
		selected := g.indices.get(destination_index)
		destination_index[g.axis] = if selected < 0 {
			selected + g.input_shape[g.axis]
		} else {
			selected
		}
		destination := flat_index_from_coordinate(destination_index, g.input_shape)
		destinations[update_position] = destination
		last_update_by_destination[destination] = update_position
	}
	for destination, _ in last_update_by_destination {
		mut destination_index := []int{len: g.input_shape.len}
		mut remaining := destination
		for dimension := g.input_shape.len - 1; dimension >= 0; dimension-- {
			destination_index[dimension] = remaining % g.input_shape[dimension]
			remaining /= g.input_shape[dimension]
		}
		input_gradient.set(destination_index, vtl.cast[T](0))
	}
	mut update_gradient_values := []T{len: g.indices.size}
	for update_position in 0 .. g.indices.size {
		if last_update_by_destination[destinations[update_position]] != update_position {
			continue
		}
		mut update_index := g.indices.nth_index(update_position)
		selected := g.indices.get(update_index)
		update_index[g.axis] = if selected < 0 {
			selected + g.input_shape[g.axis]
		} else {
			selected
		}
		update_gradient_values[update_position] = gradient.get(update_index)
	}
	update_gradient := vtl.from_array[T](update_gradient_values, g.indices.shape)!
	return [input_gradient, update_gradient]
}

fn put_along_axis_backward_dispatch[T](gate voidptr, payload voidptr) ![]voidptr {
	typed_gate := unsafe { &PutAlongAxisGate[T](gate) }
	typed_payload := unsafe { &Payload[T](payload) }
	tensors := typed_gate.backward(typed_payload.variable.grad)!
	return tensor_ptrs_to_voidptrs[T](tensors)
}

// put replaces row-major flat positions and tracks gradients for the source
// and updates. Short update tensors repeat in the same order as Tensor.put.
pub fn (v &Variable[T]) put(indices &vtl.Tensor[int], updates &Variable[T]) !&Variable[T] {
	return v.put_with_mode(indices, updates, .raise)
}

// put_with_mode is the differentiable counterpart of Tensor.put_with_mode.
pub fn (v &Variable[T]) put_with_mode(indices &vtl.Tensor[int], updates &Variable[T], mode vtl.PutMode) !&Variable[T] {
	mut value := v.value.copy(.row_major)
	value.put_with_mode[T](indices, updates.value, mode)!
	needs_grad := v.requires_grad || updates.requires_grad
	mut result := variable[T](v.context, value, requires_grad: needs_grad)
	if needs_grad {
		mut destinations := []int{cap: indices.size}
		for position in 0 .. indices.size {
			destinations << normalize_flat_put_index(indices.get_nth[int](position), v.value.size, mode)!
		}
		gate := &PutGate[T]{
			destinations:  destinations
			updates_shape: updates.value.shape.clone()
			update_size:   updates.value.size
		}
		register[T]('Put', voidptr(gate), put_backward_dispatch[T], result, [v, updates])!
	}
	return result
}

struct PutGate[T] {
	destinations  []int
	updates_shape []int
	update_size   int
}

fn (g &PutGate[T]) backward(gradient &vtl.Tensor[T]) ![]&vtl.Tensor[T] {
	mut input_gradient := gradient.copy(.row_major)
	mut last_update_by_destination := map[int]int{}
	for update_position, destination in g.destinations {
		last_update_by_destination[destination] = update_position
	}
	for destination, _ in last_update_by_destination {
		input_gradient.set_nth[T](destination, vtl.cast[T](0))
	}
	mut update_gradient_values := []T{len: g.update_size}
	for update_position, destination in g.destinations {
		if last_update_by_destination[destination] == update_position {
			update_position_in_values := update_position % g.update_size
			update_gradient_values[update_position_in_values] += gradient.get_nth[T](destination)
		}
	}
	update_gradient := vtl.from_array[T](update_gradient_values, g.updates_shape)!
	return [input_gradient, update_gradient]
}

fn put_backward_dispatch[T](gate voidptr, payload voidptr) ![]voidptr {
	typed_gate := unsafe { &PutGate[T](gate) }
	typed_payload := unsafe { &Payload[T](payload) }
	tensors := typed_gate.backward(typed_payload.variable.grad)!
	return tensor_ptrs_to_voidptrs[T](tensors)
}

// putmask writes values into a copy at true mask positions and propagates
// gradients to untouched input positions and the repeated update values.
pub fn (v &Variable[T]) putmask(mask &vtl.Tensor[bool], updates &Variable[T]) !&Variable[T] {
	mut value := v.value.copy(.row_major)
	value.putmask[T](mask, updates.value)!
	needs_grad := v.requires_grad || updates.requires_grad
	mut result := variable[T](v.context, value, requires_grad: needs_grad)
	if needs_grad {
		mut selected_flat_indices := []int{}
		for flat_index in 0 .. mask.size {
			if mask.get_nth[bool](flat_index) {
				selected_flat_indices << flat_index
			}
		}
		gate := &PutMaskGate[T]{
			selected_flat_indices: selected_flat_indices
			updates_shape:         updates.value.shape.clone()
			update_size:           updates.value.size
		}
		register[T]('PutMask', voidptr(gate), putmask_backward_dispatch[T], result, [
			v,
			updates,
		])!
	}
	return result
}

struct PutMaskGate[T] {
	selected_flat_indices []int
	updates_shape         []int
	update_size           int
}

fn (g &PutMaskGate[T]) backward(gradient &vtl.Tensor[T]) ![]&vtl.Tensor[T] {
	mut input_gradient := gradient.copy(.row_major)
	mut update_gradient_values := []T{len: g.update_size}
	for flat_index in g.selected_flat_indices {
		input_gradient.set_nth[T](flat_index, vtl.cast[T](0))
		update_position := flat_index % g.update_size
		update_gradient_values[update_position] += gradient.get_nth[T](flat_index)
	}
	update_gradient := vtl.from_array[T](update_gradient_values, g.updates_shape)!
	return [input_gradient, update_gradient]
}

fn putmask_backward_dispatch[T](gate voidptr, payload voidptr) ![]voidptr {
	typed_gate := unsafe { &PutMaskGate[T](gate) }
	typed_payload := unsafe { &Payload[T](payload) }
	tensors := typed_gate.backward(typed_payload.variable.grad)!
	return tensor_ptrs_to_voidptrs[T](tensors)
}

fn normalize_flat_put_index(selected int, size int, mode vtl.PutMode) !int {
	if size == 0 {
		return error('put cannot index an empty tensor')
	}
	return match mode {
		.raise {
			index := if selected < 0 { selected + size } else { selected }
			if index < 0 || index >= size {
				return error('put index ${selected} is out of range for flattened size ${size}')
			}
			index
		}
		.wrap {
			wrapped_index := selected % size
			if wrapped_index < 0 { wrapped_index + size } else { wrapped_index }
		}
		.clip {
			if selected < 0 {
				0
			} else if selected >= size {
				size - 1
			} else {
				selected
			}
		}
	}
}

fn flat_index_from_coordinate(coordinate []int, shape []int) int {
	mut flat_index := 0
	for dimension, value in coordinate {
		flat_index = flat_index * shape[dimension] + value
	}
	return flat_index
}

struct SliceBackwardMapping {
	input_shape []int
	starts      []int
	steps       []int
	output_axes []int
}

fn variable_slice_result[T](parent &Variable[T], value &vtl.Tensor[T], mapping SliceBackwardMapping) !&Variable[T] {
	mut result := variable[T](parent.context, value, requires_grad: parent.requires_grad)
	if parent.requires_grad {
		gate := &SliceGate[T]{ mapping: mapping }
		register[T]('Slice', voidptr(gate), slice_backward_dispatch[T], result, [parent])!
	}
	return result
}

fn slice_backward_mapping(input_shape []int, selectors [][]int, output_shape []int) !SliceBackwardMapping {
	mut starts := []int{len: input_shape.len}
	mut steps := []int{len: input_shape.len, init: 1}
	mut output_axes := []int{len: input_shape.len, init: -1}
	mut output_axis := 0
	for dimension, size in input_shape {
		selector := if dimension < selectors.len { selectors[dimension] } else { []int{} }
		mut start := 0
		mut step := 1
		mut keep_axis := true
		match selector.len {
			0 {}
			1 {
				start = selector[0]
				if start < 0 {
					start += size
				}
				keep_axis = false
			}
			2 {
				start = selector[0]
				mut stop := selector[1]
				if start < 0 {
					start += size
				}
				if stop < 0 {
					stop += size
				}
				keep_axis = start != stop
			}
			3 {
				start = selector[0]
				mut stop := selector[1]
				step = selector[2]
				if start < 0 {
					start += size
				}
				if stop < 0 {
					stop += size
				}
				abs_step := if step < 0 { -step } else { step }
				offset := stop - start
				slice_size := offset / abs_step + offset % abs_step
				keep_axis = slice_size != 0
			}
			else {}
		}
		starts[dimension] = start
		steps[dimension] = step
		if keep_axis {
			if output_axis >= output_shape.len {
				return error('Variable.slice: output shape does not match the input slice mapping')
			}
			output_axes[dimension] = output_axis
			output_axis++
		}
	}
	if output_axis != output_shape.len {
		return error('Variable.slice: output shape does not match the input slice mapping')
	}
	return SliceBackwardMapping{
		input_shape: input_shape.clone()
		starts:      starts
		steps:       steps
		output_axes: output_axes
	}
}

fn slice_hilo_backward_mapping(input_shape []int, starts_in []int, stops_in []int, output_shape []int) !SliceBackwardMapping {
	mut starts := []int{len: input_shape.len}
	mut steps := []int{len: input_shape.len, init: 1}
	mut output_axes := []int{len: input_shape.len, init: -1}
	mut output_axis := 0
	for dimension, size in input_shape {
		mut start := if dimension < starts_in.len { starts_in[dimension] } else { 0 }
		mut stop := if dimension < stops_in.len { stops_in[dimension] } else { size }
		if start < 0 {
			start += size
		}
		if stop < 0 {
			stop += size
		}
		starts[dimension] = start
		if start != stop {
			if output_axis >= output_shape.len {
				return error('Variable.slice_hilo: output shape does not match the input slice mapping')
			}
			output_axes[dimension] = output_axis
			output_axis++
		}
	}
	if output_axis != output_shape.len {
		return error('Variable.slice_hilo: output shape does not match the input slice mapping')
	}
	return SliceBackwardMapping{
		input_shape: input_shape.clone()
		starts:      starts
		steps:       steps
		output_axes: output_axes
	}
}

struct SliceGate[T] {
	mapping SliceBackwardMapping
}

fn (g &SliceGate[T]) backward(gradient &vtl.Tensor[T]) ![]&vtl.Tensor[T] {
	mut input_gradient := vtl.zeros[T](g.mapping.input_shape)
	mut input_index := []int{len: g.mapping.input_shape.len}
	for flat_index in 0 .. gradient.size {
		output_index := gradient.nth_index(flat_index)
		for dimension in 0 .. input_index.len {
			input_index[dimension] = g.mapping.starts[dimension]
			if g.mapping.output_axes[dimension] >= 0 {
				axis := g.mapping.output_axes[dimension]
				input_index[dimension] += output_index[axis] * g.mapping.steps[dimension]
			}
		}
		input_gradient.set(input_index, gradient.get(output_index))
	}
	return [input_gradient]
}

fn slice_backward_dispatch[T](gate voidptr, payload voidptr) ![]voidptr {
	typed_gate := unsafe { &SliceGate[T](gate) }
	typed_payload := unsafe { &Payload[T](payload) }
	tensors := typed_gate.backward(typed_payload.variable.grad)!
	return tensor_ptrs_to_voidptrs[T](tensors)
}
