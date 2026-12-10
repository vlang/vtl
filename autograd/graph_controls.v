module autograd

import vtl

// zero_grad resets a variable's accumulated gradient without touching the
// computational graph. It is useful when reusing variables across steps.
pub fn (mut v Variable[T]) zero_grad() {
	if !v.requires_grad {
		return
	}
	v.grad = vtl.zeros_like[T](v.value)
	v.grad_buffer_fresh = false
}

// clear_graph drops all queued graph nodes without running backprop. Pending
// results remain valid tensors; their gradients are simply no longer
// reachable. This is the explicit way to free a graph after inference-only use.
pub fn (mut ctx Context[T]) clear_graph() {
	ctx.nodes = []&Node[T]{}
}

fn fill_gradient[T](mut gradient &vtl.Tensor[T], value T) {
	if gradient.is_row_major_contiguous() && gradient.data.data.len == gradient.size {
		for index in 0 .. gradient.size {
			gradient.data.data[index] = value
		}
	} else {
		for index in 0 .. gradient.size {
			gradient.set_nth[T](index, value)
		}
	}
}

// backprop_retain backpropagates from v without consuming the graph, so the
// same forward pass can be differentiated again. Intermediate gradients up to
// v are reset in place before each pass (keeping tensor aliasing intact),
// `v.grad` is seeded to 1 on the terminal loss node, and leaf gradients
// accumulate like PyTorch's .grad.
pub fn (mut v Variable[T]) backprop_retain() ! {
	mut target := -1
	for index := v.context.nodes.len - 1; index >= 0; index-- {
		if v.context.nodes[index].payload.variable == v {
			target = index
			break
		}
	}
	if target < 0 {
		return error('backprop_retain: output variable is not in the context graph')
	}
	for index := target; index >= 0; index-- {
		mut output := v.context.nodes[index].payload.variable
		fill_gradient[T](mut output.grad, vtl.cast[T](0))
	}
	fill_gradient[T](mut v.grad, vtl.cast[T](1))
	for index := target; index >= 0; index-- {
		node := v.context.nodes[index]
		diff_ptrs := node.backward(node.gate, voidptr(node.payload))!
		for i, diff_ptr in diff_ptrs {
			diff := unsafe { &vtl.Tensor[T](diff_ptr) }
			mut parent := node.parents[i]
			if parent.requires_grad {
				parent.grad = accumulate_gradient[T](parent.grad, diff)!
				parent.grad_buffer_fresh = false
			}
		}
	}
}

// with_grad runs `f` with a temporary gradient-tracking setting and restores
// the previous value even when `f` fails.
pub fn with_grad[T, R](mut ctx Context[T], enabled bool, f fn () !R) !R {
	previous := ctx.no_grad
	ctx.no_grad = !enabled
	defer {
		ctx.no_grad = previous
	}
	return f()
}

// with_grad_block is the void-callback counterpart of with_grad. V generics
// cannot instantiate R = void, so a separate helper is needed for blocks that
// do not produce a value.
pub fn with_grad_block[T](mut ctx Context[T], enabled bool, f fn () !) ! {
	previous := ctx.no_grad
	ctx.no_grad = !enabled
	defer {
		ctx.no_grad = previous
	}
	f()!
}

// no_grad runs a void callback without recording graph nodes.
pub fn no_grad[T](mut ctx Context[T], f fn () !) ! {
	return with_grad_block[T](mut ctx, false, f)
}
