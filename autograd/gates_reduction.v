module autograd

import vtl
import vtl.stats as vtl_stats

// SumGate implements sum reduction.
// backward: grad broadcast back to input shape
pub struct SumGate[T] {
pub:
	shape []int
	axis  int
}

// sum_gate exposes this operation as part of the public API.
pub fn sum_gate[T](shape []int, axis int) &SumGate[T] {
	return &SumGate[T]{
		shape: shape
		axis:  axis
	}
}

// backward exposes this operation as part of the public API.
pub fn (g &SumGate[T]) backward(payload &Payload[T]) ![]&vtl.Tensor[T] {
	gradient := payload.variable.grad
	// Broadcast gradient back to original shape
	r0 := reduction_gradient_broadcast[T](gradient, g.shape, g.axis)!
	return [r0]
}

fn reduction_gradient_broadcast[T](gradient &vtl.Tensor[T], shape []int, axis int) !&vtl.Tensor[T] {
	if shape.len == 0 {
		return vtl.from_array([gradient.get_nth(0)], []int{})
	}
	mut expanded_gradient := gradient
	if axis >= 0 && gradient.rank() == shape.len - 1 {
		mut expanded_shape := shape.clone()
		expanded_shape[axis] = 1
		expanded_gradient = gradient.reshape[T](expanded_shape)!
	}
	return expanded_gradient.broadcast_to[T](shape)
}

fn sum_gate_backward_dispatch[T](gate voidptr, payload voidptr) ![]voidptr {
	typed_payload := unsafe { &Payload[T](payload) }
	tensors := unsafe { (&SumGate[T](gate)).backward(typed_payload)! }
	return tensor_ptrs_to_voidptrs[T](tensors)
}

// cache exposes this operation as part of the public API.
pub fn (g &SumGate[T]) cache(mut result Variable[T], args ...CacheParam) ! {
	a := args[0]
	match a {
		Variable[T] {
			register[T]('Sum', voidptr(g), sum_gate_backward_dispatch[T], result, [a])!
		}
		else {
			return error('SumGate: a must be a Variable')
		}
	}
}

// MeanGate implements mean reduction.
// backward: grad broadcast to input shape / num_elements
pub struct MeanGate[T] {
pub:
	shape     []int
	axis      int
	num_elems int
}

// mean_gate exposes this operation as part of the public API.
pub fn mean_gate[T](shape []int, axis int, num_elems int) &MeanGate[T] {
	return &MeanGate[T]{
		shape:     shape
		axis:      axis
		num_elems: num_elems
	}
}

// backward exposes this operation as part of the public API.
pub fn (g &MeanGate[T]) backward(payload &Payload[T]) ![]&vtl.Tensor[T] {
	gradient := payload.variable.grad
	broadcasted := reduction_gradient_broadcast[T](gradient, g.shape, g.axis)!
	scale := vtl.cast[T](g.num_elems)
	r0 := broadcasted.divide_scalar[T](scale)!
	return [r0]
}

fn mean_gate_backward_dispatch[T](gate voidptr, payload voidptr) ![]voidptr {
	typed_payload := unsafe { &Payload[T](payload) }
	tensors := unsafe { (&MeanGate[T](gate)).backward(typed_payload)! }
	return tensor_ptrs_to_voidptrs[T](tensors)
}

// cache exposes this operation as part of the public API.
pub fn (g &MeanGate[T]) cache(mut result Variable[T], args ...CacheParam) ! {
	a := args[0]
	match a {
		Variable[T] {
			register[T]('Mean', voidptr(g), mean_gate_backward_dispatch[T], result, [
				a,
			])!
		}
		else {
			return error('MeanGate: a must be a Variable')
		}
	}
}

// MultiAxisReductionGate implements sum and mean reductions over several
// axes. Backward restores the reduced dimensions and broadcasts to the input.
struct MultiAxisReductionGate[T] {
pub:
	shape     []int
	axes      []int
	keepdims  bool
	num_elems int
	mean      bool
}

// multi_axis_reduction_gate creates a gate for a multi-axis reduction.
fn multi_axis_reduction_gate[T](shape []int, axes []int, keepdims bool, num_elems int, mean bool) &MultiAxisReductionGate[T] {
	return &MultiAxisReductionGate[T]{
		shape:     shape.clone()
		axes:      axes.clone()
		keepdims:  keepdims
		num_elems: num_elems
		mean:      mean
	}
}

// backward restores reduced axes before broadcasting the gradient.
fn (g &MultiAxisReductionGate[T]) backward(payload &Payload[T]) ![]&vtl.Tensor[T] {
	gradient := payload.variable.grad
	broadcasted := multi_axis_reduction_gradient_broadcast[T](gradient, g.shape, g.axes, g.keepdims)!
	if !g.mean {
		return [broadcasted]
	}
	if g.num_elems <= 0 {
		return [vtl.zeros[T](g.shape, vtl.TensorData{})]
	}
	return [broadcasted.divide_scalar[T](vtl.cast[T](g.num_elems))!]
}

fn multi_axis_reduction_gradient_broadcast[T](gradient &vtl.Tensor[T], shape []int, axes []int, keepdims bool) !&vtl.Tensor[T] {
	if axes.len == 0 || keepdims {
		return gradient.broadcast_to[T](shape)
	}
	mut reduced := []bool{len: shape.len}
	for axis in axes {
		reduced[axis] = true
	}
	mut expanded_shape := []int{cap: shape.len}
	mut gradient_axis := 0
	for axis in 0 .. shape.len {
		if reduced[axis] {
			expanded_shape << 1
		} else {
			if gradient_axis >= gradient.shape.len {
				return error('multi-axis reduction gradient rank does not match input shape')
			}
			expanded_shape << gradient.shape[gradient_axis]
			gradient_axis++
		}
	}
	if gradient_axis != gradient.shape.len {
		return error('multi-axis reduction gradient rank does not match input shape')
	}
	mut expanded_gradient := gradient
	if gradient.shape != expanded_shape {
		expanded_gradient = gradient.reshape[T](expanded_shape)!
	}
	return expanded_gradient.broadcast_to[T](shape)
}

fn multi_axis_reduction_gate_backward_dispatch[T](gate voidptr, payload voidptr) ![]voidptr {
	typed_payload := unsafe { &Payload[T](payload) }
	tensors := unsafe { (&MultiAxisReductionGate[T](gate)).backward(typed_payload)! }
	return tensor_ptrs_to_voidptrs[T](tensors)
}

// cache registers this reduction's backward rule on its input variable.
fn (g &MultiAxisReductionGate[T]) cache(mut result Variable[T], args ...CacheParam) ! {
	a := args[0]
	match a {
		Variable[T] {
			register[T]('MultiAxisReduction', voidptr(g), multi_axis_reduction_gate_backward_dispatch[T], result, [a])!
		}
		else {
			return error('MultiAxisReductionGate: a must be a Variable')
		}
	}
}

// CumsumGate reverses the cumulative-sum operation by accumulating output
// gradients from the end of each axis slice toward its beginning.
pub struct CumsumGate[T] {
pub:
	shape []int
	axis  int
}

// cumsum_gate creates a cumulative-sum gradient gate.
pub fn cumsum_gate[T](shape []int, axis int) &CumsumGate[T] {
	return &CumsumGate[T]{
		shape: shape
		axis:  axis
	}
}

// backward computes the reverse cumulative sum of the output gradient.
pub fn (g &CumsumGate[T]) backward(payload &Payload[T]) ![]&vtl.Tensor[T] {
	mut result := vtl.zeros[T](g.shape, vtl.TensorData{})
	if result.size == 0 {
		return [result]
	}
	if g.axis < 0 {
		gradient := payload.variable.grad
		mut acc := vtl.cast[T](0)
		for i := result.size - 1; i >= 0; i-- {
			acc += gradient.get_nth(i)
			result.set_nth(i, acc)
		}
		return [result]
	}
	rank := g.shape.len
	mut strides := []int{len: rank}
	strides[rank - 1] = 1
	for i := rank - 2; i >= 0; i-- {
		strides[i] = strides[i + 1] * g.shape[i + 1]
	}
	axis_stride := strides[g.axis]
	n_axis := g.shape[g.axis]
	gradient := payload.variable.grad
	mut outer_idx := []int{len: rank}
	for {
		mut base_lin := 0
		for i := 0; i < rank; i++ {
			base_lin += outer_idx[i] * strides[i]
		}
		mut acc := vtl.cast[T](0)
		for j := n_axis - 1; j >= 0; j-- {
			lin := base_lin + j * axis_stride
			acc += gradient.get_nth(lin)
			result.set_nth(lin, acc)
		}
		mut done := true
		for i := rank - 1; i >= 0; i-- {
			if i == g.axis {
				continue
			}
			outer_idx[i]++
			if outer_idx[i] < g.shape[i] {
				done = false
				break
			}
			outer_idx[i] = 0
		}
		if done {
			break
		}
	}
	return [result]
}

fn cumsum_gate_backward_dispatch[T](gate voidptr, payload voidptr) ![]voidptr {
	typed_payload := unsafe { &Payload[T](payload) }
	tensors := unsafe { (&CumsumGate[T](gate)).backward(typed_payload)! }
	return tensor_ptrs_to_voidptrs[T](tensors)
}

// cache registers the cumulative-sum backward rule on its input variable.
pub fn (g &CumsumGate[T]) cache(mut result Variable[T], args ...CacheParam) ! {
	a := args[0]
	match a {
		Variable[T] {
			register[T]('Cumsum', voidptr(g), cumsum_gate_backward_dispatch[T], result, [a])!
		}
		else {
			return error('CumsumGate: a must be a Variable')
		}
	}
}

// CumprodGate stores the input values needed to differentiate cumulative
// products, including slices that contain zero values.
pub struct CumprodGate[T] {
pub:
	input &vtl.Tensor[T] = unsafe { nil }
	axis  int
}

// cumprod_gate creates a cumulative-product gradient gate.
pub fn cumprod_gate[T](input &vtl.Tensor[T], axis int) &CumprodGate[T] {
	return &CumprodGate[T]{
		input: input
		axis:  axis
	}
}

// backward computes product gradients without division, so zero inputs are
// handled correctly.
pub fn (g &CumprodGate[T]) backward(payload &Payload[T]) ![]&vtl.Tensor[T] {
	shape := g.input.shape
	mut result := vtl.zeros[T](shape, vtl.TensorData{})
	if result.size == 0 {
		return [result]
	}
	if g.axis < 0 {
		gradient := payload.variable.grad
		mut prefix_products := []T{len: result.size}
		mut prefix_product := vtl.cast[T](1)
		for i in 0 .. result.size {
			prefix_products[i] = prefix_product
			prefix_product *= g.input.get_nth(i)
		}
		mut suffix_gradient := vtl.cast[T](0)
		for i := result.size - 1; i >= 0; i-- {
			if i + 1 < result.size {
				suffix_gradient = gradient.get_nth(i) + g.input.get_nth(i + 1) * suffix_gradient
			} else {
				suffix_gradient = gradient.get_nth(i)
			}
			result.set_nth(i, prefix_products[i] * suffix_gradient)
		}
		return [result]
	}
	rank := shape.len
	mut strides := []int{len: rank}
	strides[rank - 1] = 1
	for i := rank - 2; i >= 0; i-- {
		strides[i] = strides[i + 1] * shape[i + 1]
	}
	axis_stride := strides[g.axis]
	n_axis := shape[g.axis]
	gradient := payload.variable.grad
	mut prefix_products := []T{len: n_axis}
	mut outer_idx := []int{len: rank}
	for {
		mut base_lin := 0
		for i := 0; i < rank; i++ {
			base_lin += outer_idx[i] * strides[i]
		}
		mut prefix_product := vtl.cast[T](1)
		for j := 0; j < n_axis; j++ {
			lin := base_lin + j * axis_stride
			prefix_products[j] = prefix_product
			prefix_product *= g.input.get_nth(lin)
		}
		mut suffix_gradient := vtl.cast[T](0)
		for j := n_axis - 1; j >= 0; j-- {
			lin := base_lin + j * axis_stride
			if j + 1 < n_axis {
				next_lin := lin + axis_stride
				suffix_gradient = gradient.get_nth(lin) + g.input.get_nth(next_lin) * suffix_gradient
			} else {
				suffix_gradient = gradient.get_nth(lin)
			}
			result.set_nth(lin, prefix_products[j] * suffix_gradient)
		}
		mut done := true
		for i := rank - 1; i >= 0; i-- {
			if i == g.axis {
				continue
			}
			outer_idx[i]++
			if outer_idx[i] < shape[i] {
				done = false
				break
			}
			outer_idx[i] = 0
		}
		if done {
			break
		}
	}
	return [result]
}

fn cumprod_gate_backward_dispatch[T](gate voidptr, payload voidptr) ![]voidptr {
	typed_payload := unsafe { &Payload[T](payload) }
	tensors := unsafe { (&CumprodGate[T](gate)).backward(typed_payload)! }
	return tensor_ptrs_to_voidptrs[T](tensors)
}

// cache registers the cumulative-product backward rule on its input variable.
pub fn (g &CumprodGate[T]) cache(mut result Variable[T], args ...CacheParam) ! {
	a := args[0]
	match a {
		Variable[T] {
			register[T]('Cumprod', voidptr(g), cumprod_gate_backward_dispatch[T], result, [a])!
		}
		else {
			return error('CumprodGate: a must be a Variable')
		}
	}
}

// ReshapeGate stores the original shape for backward pass.
// backward: grad reshaped back to original shape
pub struct ReshapeGate[T] {
pub:
	orig_shape []int
}

// reshape_gate exposes this operation as part of the public API.
pub fn reshape_gate[T](orig_shape []int) &ReshapeGate[T] {
	return &ReshapeGate[T]{
		orig_shape: orig_shape
	}
}

// backward exposes this operation as part of the public API.
pub fn (g &ReshapeGate[T]) backward(payload &Payload[T]) ![]&vtl.Tensor[T] {
	gradient := payload.variable.grad
	r0 := gradient.reshape[T](g.orig_shape)!
	return [r0]
}

fn reshape_gate_backward_dispatch[T](gate voidptr, payload voidptr) ![]voidptr {
	typed_payload := unsafe { &Payload[T](payload) }
	tensors := unsafe { (&ReshapeGate[T](gate)).backward(typed_payload)! }
	return tensor_ptrs_to_voidptrs[T](tensors)
}

// cache exposes this operation as part of the public API.
pub fn (g &ReshapeGate[T]) cache(mut result Variable[T], args ...CacheParam) ! {
	a := args[0]
	match a {
		Variable[T] {
			register[T]('Reshape', voidptr(g), reshape_gate_backward_dispatch[T], result, [
				a,
			])!
		}
		else {
			return error('ReshapeGate: a must be a Variable')
		}
	}
}

// TransposeGate stores the permutation for backward.
// backward: grad transposed back with inverse permutation
pub struct TransposeGate[T] {
pub:
	perm  []int
	iperm []int
}

// transpose_gate exposes this operation as part of the public API.
pub fn transpose_gate[T](perm []int) &TransposeGate[T] {
	// Compute inverse permutation
	mut iperm := []int{len: perm.len}
	for i, p in perm {
		iperm[p] = i
	}
	return &TransposeGate[T]{
		perm:  perm
		iperm: iperm
	}
}

// backward exposes this operation as part of the public API.
pub fn (g &TransposeGate[T]) backward(payload &Payload[T]) ![]&vtl.Tensor[T] {
	gradient := payload.variable.grad
	// Transpose with inverse permutation to get original gradient
	r0 := gradient.transpose(g.iperm)!
	return [r0]
}

fn transpose_gate_backward_dispatch[T](gate voidptr, payload voidptr) ![]voidptr {
	typed_payload := unsafe { &Payload[T](payload) }
	tensors := unsafe { (&TransposeGate[T](gate)).backward(typed_payload)! }
	return tensor_ptrs_to_voidptrs[T](tensors)
}

// cache exposes this operation as part of the public API.
pub fn (g &TransposeGate[T]) cache(mut result Variable[T], args ...CacheParam) ! {
	a := args[0]
	match a {
		Variable[T] {
			register[T]('Transpose', voidptr(g), transpose_gate_backward_dispatch[T], result, [
				a,
			])!
		}
		else {
			return error('TransposeGate: a must be a Variable')
		}
	}
}

// RollGate stores the inverse permutation needed by the roll backward pass.
pub struct RollGate[T] {
pub:
	flat        bool
	flat_shift  int
	axes        []int
	axis_shifts []int
}

// roll_gate creates the inverse shift for a flattened or axis-wise roll.
pub fn roll_gate[T](input &vtl.Tensor[T], shift int, axes []int) !&RollGate[T] {
	if axes.len == 0 {
		mut inverse_shift := 0
		if input.size > 0 {
			mut forward_shift := shift % input.size
			if forward_shift < 0 {
				forward_shift += input.size
			}
			if forward_shift != 0 {
				inverse_shift = input.size - forward_shift
			}
		}
		return &RollGate[T]{
			flat:       true
			flat_shift: inverse_shift
		}
	}
	shifts := []int{len: axes.len, init: shift}
	return roll_shifts_gate[T](input, shifts, axes)
}

// roll_shifts_gate creates inverse shifts for paired axes and shift values.
pub fn roll_shifts_gate[T](input &vtl.Tensor[T], shifts []int, axes []int) !&RollGate[T] {
	if shifts.len != axes.len {
		return error('roll_shifts: shifts and axes must have the same length')
	}
	rank := input.rank()
	mut forward_shifts := []int{len: rank}
	mut selected_axes := []bool{len: rank}
	for i, axis in axes {
		normalized_axis := if axis < 0 { axis + rank } else { axis }
		if normalized_axis < 0 || normalized_axis >= rank {
			return error('roll: axis ${axis} out of bounds for tensor with ${rank} dimensions')
		}
		dimension := input.shape[normalized_axis]
		if dimension == 0 {
			selected_axes[normalized_axis] = true
			continue
		}
		mut normalized_shift := shifts[i] % dimension
		if normalized_shift < 0 {
			normalized_shift += dimension
		}
		combined := forward_shifts[normalized_axis] + normalized_shift
		forward_shifts[normalized_axis] = if combined >= dimension {
			combined - dimension
		} else {
			combined
		}
		selected_axes[normalized_axis] = true
	}
	mut unique_axes := []int{cap: axes.len}
	mut inverse_shifts := []int{cap: axes.len}
	for axis in 0 .. rank {
		if selected_axes[axis] {
			unique_axes << axis
			forward_shift := forward_shifts[axis]
			inverse_shifts << if forward_shift == 0 { 0 } else { input.shape[axis] - forward_shift }
		}
	}
	return &RollGate[T]{
		axes:        unique_axes
		axis_shifts: inverse_shifts
	}
}

// backward rolls the output gradient by the inverse of the forward shift.
pub fn (g &RollGate[T]) backward(payload &Payload[T]) ![]&vtl.Tensor[T] {
	gradient := payload.variable.grad
	input_gradient := if g.flat {
		vtl.roll_flat[T](gradient, g.flat_shift)!
	} else {
		vtl.roll_shifts[T](gradient, g.axis_shifts, g.axes)!
	}
	return [input_gradient]
}

fn roll_gate_backward_dispatch[T](gate voidptr, payload voidptr) ![]voidptr {
	typed_payload := unsafe { &Payload[T](payload) }
	tensors := unsafe { (&RollGate[T](gate)).backward(typed_payload)! }
	return tensor_ptrs_to_voidptrs[T](tensors)
}

// cache registers the input variable for roll backpropagation.
pub fn (g &RollGate[T]) cache(mut result Variable[T], args ...CacheParam) ! {
	a := args[0]
	match a {
		Variable[T] {
			register[T]('Roll', voidptr(g), roll_gate_backward_dispatch[T], result, [a])!
		}
		else {
			return error('RollGate: a must be a Variable')
		}
	}
}

// Rot90Gate stores the plane and turn count needed to invert a 90-degree
// rotation during backpropagation.
pub struct Rot90Gate[T] {
pub:
	k    int
	axes []int
}

// rot90_gate validates and normalizes the axes using the input tensor shape.
pub fn rot90_gate[T](input &vtl.Tensor[T], k int, axes []int) !&Rot90Gate[T] {
	if input.rank() < 2 {
		return error('rot90: tensor must have at least two dimensions')
	}
	if axes.len != 2 {
		return error('rot90: exactly two axes are required')
	}
	mut normalized_axes := axes.clone()
	for i, axis in normalized_axes {
		if axis < 0 {
			normalized_axes[i] += input.rank()
		}
		if normalized_axes[i] < 0 || normalized_axes[i] >= input.rank() {
			return error('rot90: axes ${axes} out of bounds for tensor with ${input.rank()} dimensions')
		}
	}
	if normalized_axes[0] == normalized_axes[1] {
		return error('rot90: axes must be different')
	}
	return &Rot90Gate[T]{
		k:    ((k % 4) + 4) % 4
		axes: normalized_axes
	}
}

// backward applies the inverse rotation to the output gradient.
pub fn (g &Rot90Gate[T]) backward(payload &Payload[T]) ![]&vtl.Tensor[T] {
	return [vtl.rot90_axes[T](payload.variable.grad, -g.k, g.axes)!]
}

fn rot90_gate_backward_dispatch[T](gate voidptr, payload voidptr) ![]voidptr {
	typed_payload := unsafe { &Payload[T](payload) }
	tensors := unsafe { (&Rot90Gate[T](gate)).backward(typed_payload)! }
	return tensor_ptrs_to_voidptrs[T](tensors)
}

// cache registers the input variable for rot90 backpropagation.
pub fn (g &Rot90Gate[T]) cache(mut result Variable[T], args ...CacheParam) ! {
	a := args[0]
	match a {
		Variable[T] {
			register[T]('Rot90', voidptr(g), rot90_gate_backward_dispatch[T], result, [a])!
		}
		else {
			return error('Rot90Gate: a must be a Variable')
		}
	}
}

// FlipGate records the axes to reverse during the backward pass. Flipping is
// its own inverse, so the same axes map output gradients back to the input.
pub struct FlipGate[T] {
pub:
	axes []int
}

// flip_gate creates a gradient gate for the selected axes.
pub fn flip_gate[T](axes []int) &FlipGate[T] {
	return &FlipGate[T]{
		axes: axes.clone()
	}
}

// backward flips the output gradient over the same axes as the forward pass.
pub fn (g &FlipGate[T]) backward(payload &Payload[T]) ![]&vtl.Tensor[T] {
	return [payload.variable.grad.flip[T](...g.axes)!]
}

fn flip_gate_backward_dispatch[T](gate voidptr, payload voidptr) ![]voidptr {
	typed_payload := unsafe { &Payload[T](payload) }
	tensors := unsafe { (&FlipGate[T](gate)).backward(typed_payload)! }
	return tensor_ptrs_to_voidptrs[T](tensors)
}

// cache registers the input variable for flip backpropagation.
pub fn (g &FlipGate[T]) cache(mut result Variable[T], args ...CacheParam) ! {
	a := args[0]
	match a {
		Variable[T] {
			register[T]('Flip', voidptr(g), flip_gate_backward_dispatch[T], result, [a])!
		}
		else {
			return error('FlipGate: a must be a Variable')
		}
	}
}

// RepeatGate stores the layout needed to sum gradients from repeated copies.
pub struct RepeatGate[T] {
pub:
	shape   []int
	repeats int
	axis    int
	flatten bool
}

// repeat_gate creates backward metadata for repeat or repeat_axis.
pub fn repeat_gate[T](shape []int, repeats int, axis int, flatten bool) &RepeatGate[T] {
	return &RepeatGate[T]{
		shape:   shape.clone()
		repeats: repeats
		axis:    axis
		flatten: flatten
	}
}

// backward groups duplicate positions and adds their gradients.
pub fn (g &RepeatGate[T]) backward(payload &Payload[T]) ![]&vtl.Tensor[T] {
	mut grouped_shape := []int{cap: g.shape.len + 1}
	if g.flatten {
		mut size := 1
		for dim in g.shape {
			size *= dim
		}
		grouped_shape = [size, g.repeats]
	} else {
		for axis, dim in g.shape {
			grouped_shape << dim
			if axis == g.axis {
				grouped_shape << g.repeats
			}
		}
	}
	group_axis := if g.flatten { 0 } else { g.axis }
	grouped := payload.variable.grad.reshape[T](grouped_shape)!
	mut gradient := vtl_stats.sum_along_axis[T](grouped, group_axis + 1, false)!
	if g.flatten {
		gradient = gradient.reshape[T](g.shape)!
	}
	return [gradient]
}

fn repeat_gate_backward_dispatch[T](gate voidptr, payload voidptr) ![]voidptr {
	typed_payload := unsafe { &Payload[T](payload) }
	tensors := unsafe { (&RepeatGate[T](gate)).backward(typed_payload)! }
	return tensor_ptrs_to_voidptrs[T](tensors)
}

// cache registers the input variable for repeat backpropagation.
pub fn (g &RepeatGate[T]) cache(mut result Variable[T], args ...CacheParam) ! {
	a := args[0]
	match a {
		Variable[T] {
			register[T]('Repeat', voidptr(g), repeat_gate_backward_dispatch[T], result, [a])!
		}
		else {
			return error('RepeatGate: a must be a Variable')
		}
	}
}

// TileGate records the source shape and block repetitions needed to sum tiled
// output gradients back into the original tensor.
pub struct TileGate[T] {
pub:
	shape []int
	reps  []int
}

// tile_gate creates backward metadata for a tiled tensor.
pub fn tile_gate[T](shape []int, reps []int) &TileGate[T] {
	return &TileGate[T]{
		shape: shape.clone()
		reps:  reps.clone()
	}
}

// backward interleaves repeat/source dimensions, sums the repeat dimensions,
// then restores the original shape.
pub fn (g &TileGate[T]) backward(payload &Payload[T]) ![]&vtl.Tensor[T] {
	out_rank := if g.reps.len > g.shape.len { g.reps.len } else { g.shape.len }
	if out_rank == 0 {
		return [payload.variable.grad.reshape[T](g.shape)!]
	}
	input_padding := out_rank - g.shape.len
	repeat_padding := out_rank - g.reps.len
	mut grouped_shape := []int{cap: out_rank * 2}
	for dim in 0 .. out_rank {
		input_dim := if dim < input_padding { 1 } else { g.shape[dim - input_padding] }
		repeat_count := if dim < repeat_padding { 1 } else { g.reps[dim - repeat_padding] }
		grouped_shape << repeat_count
		grouped_shape << input_dim
	}
	mut gradient := payload.variable.grad.reshape[T](grouped_shape)!
	for axis := out_rank - 1; axis >= 0; axis-- {
		gradient = vtl_stats.sum_along_axis[T](gradient, axis * 2, false)!
	}
	return [gradient.reshape[T](g.shape)!]
}

fn tile_gate_backward_dispatch[T](gate voidptr, payload voidptr) ![]voidptr {
	typed_payload := unsafe { &Payload[T](payload) }
	tensors := unsafe { (&TileGate[T](gate)).backward(typed_payload)! }
	return tensor_ptrs_to_voidptrs[T](tensors)
}

// cache registers the input variable for tile backpropagation.
pub fn (g &TileGate[T]) cache(mut result Variable[T], args ...CacheParam) ! {
	a := args[0]
	match a {
		Variable[T] {
			register[T]('Tile', voidptr(g), tile_gate_backward_dispatch[T], result, [a])!
		}
		else {
			return error('TileGate: a must be a Variable')
		}
	}
}

// ConcatGate concatenates multiple tensors along an axis.
// backward: split gradient back into original inputs
pub struct ConcatGate[T] {
pub:
	axis   int
	splits []int // size of each input along the concat axis
}

// concat_gate exposes this operation as part of the public API.
pub fn concat_gate[T](axis int, splits []int) &ConcatGate[T] {
	return &ConcatGate[T]{
		axis:   axis
		splits: splits
	}
}

// backward exposes this operation as part of the public API.
pub fn (g &ConcatGate[T]) backward(payload &Payload[T]) ![]&vtl.Tensor[T] {
	gradient := payload.variable.grad
	// Split gradient back into len(splits) tensors
	mut results := []&vtl.Tensor[T]{}
	mut offset := 0
	for split in g.splits {
		mut lo := []int{len: gradient.rank()}
		mut hi := []int{len: gradient.rank()}
		for i := 0; i < gradient.rank(); i++ {
			if i == g.axis {
				lo[i] = offset
				hi[i] = offset + split
			} else {
				lo[i] = 0
				hi[i] = gradient.shape[i]
			}
		}
		split_t := gradient.slice_hilo(lo, hi)!
		results << split_t
		offset += split
	}
	return results
}

fn concat_gate_backward_dispatch[T](gate voidptr, payload voidptr) ![]voidptr {
	typed_payload := unsafe { &Payload[T](payload) }
	tensors := unsafe { (&ConcatGate[T](gate)).backward(typed_payload)! }
	return tensor_ptrs_to_voidptrs[T](tensors)
}

// cache exposes this operation as part of the public API.
pub fn (g &ConcatGate[T]) cache(mut result Variable[T], args ...CacheParam) ! {
	mut vars := []&Variable[T]{}
	for arg in args {
		match arg {
			Variable[T] {
				vars << arg
			}
			else {}
		}
	}
	register[T]('Concat', voidptr(g), concat_gate_backward_dispatch[T], result, vars)!
}
