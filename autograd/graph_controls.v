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
