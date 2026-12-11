module autograd

import os
import vtl

fn test_zero_grad_resets_accumulated_gradient() ! {
	c := ctx[f64]()
	mut input := c.variable(vtl.from_array([f64(2), 3], [2])!, requires_grad: true)
	mut output := input.multiply(input)!
	mut loss := output.sum()!
	loss.backprop()!
	assert input.grad.to_array().any(it != 0)

	input.zero_grad()
	assert input.grad.to_array() == [f64(0), 0]
}

fn test_clear_graph_frees_nodes_without_backprop() ! {
	mut c := ctx[f64]()
	input := c.variable(vtl.from_array([f64(2)], [1])!, requires_grad: true)
	_ = input.multiply(input)!
	assert c.len() > 0

	c.clear_graph()
	assert c.len() == 0

	later := input.add(input)!
	assert later.value.to_array() == [f64(4)]
}

fn test_with_grad_restores_previous_setting() ! {
	mut c := ctx[f64]()
	assert !c.no_grad
	input := c.variable(vtl.from_array([f64(2)], [1])!, requires_grad: true)

	tracked := with_grad[f64, bool](mut c, false, fn [input] () !bool {
		result := input.multiply(input)!
		return result.requires_grad
	})!
	assert !tracked
	assert c.len() == 0, 'no_grad operations must not be queued'
	assert !c.no_grad

	untracked := with_grad[f64, bool](mut c, true, fn [input] () !bool {
		result := input.multiply(input)!
		return result.requires_grad
	})!
	assert untracked
	assert !c.no_grad
}

fn test_with_grad_restores_setting_after_error() ! {
	mut c := ctx[f64]()
	with_grad[f64, int](mut c, false, fn () !int {
		return error('boom')
	}) or {
		assert err.msg().contains('boom')
		assert !c.no_grad
		return
	}
	assert false, 'callback error should propagate'
}

fn test_zero_grad_does_not_allocate_for_untracked_variable() ! {
	c := ctx[f64]()
	mut untracked := c.variable(vtl.from_array([f64(2), 3], [2])!, requires_grad: false)
	assert untracked.grad == untracked.value

	untracked.zero_grad()
	assert untracked.grad == untracked.value, 'untracked variable should keep its shared gradient view'
}

fn test_context_len_is_reused_for_graph_size() ! {
	source := os.read_file(os.join_path(os.dir(@FILE), 'graph_controls.v'))!
	assert !source.contains('fn (ctx &Context[T]) graph_len()'), 'Context.len() must be reused'
}

fn test_with_grad_block_supports_void_callback() ! {
	mut c := ctx[f64]()
	input := c.variable(vtl.from_array([f64(2)], [1])!, requires_grad: true)

	with_grad_block[f64](mut c, false, fn [input] () ! {
		result := input.multiply(input)!
		assert !result.requires_grad
	})!
	assert !c.no_grad
	assert c.len() == 0

	with_grad_block[f64](mut c, true, fn [input] () ! {
		result := input.multiply(input)!
		assert result.requires_grad
	})!
	assert !c.no_grad
	assert c.len() > 0
}

fn test_no_grad_helper_disables_tracking() ! {
	mut c := ctx[f64]()
	input := c.variable(vtl.from_array([f64(2)], [1])!, requires_grad: true)

	no_grad[f64](mut c, fn [input] () ! {
		result := input.multiply(input)!
		assert !result.requires_grad
	})!
	assert !c.no_grad
	assert c.len() == 0
}

fn test_backprop_retain_keeps_graph_for_reuse() ! {
	c := ctx[f64]()
	input := c.variable(vtl.from_array([f64(2), 3], [2])!, requires_grad: true)
	output := input.multiply(input)!
	mut loss := output.sum()!
	loss.backprop_retain()!
	assert input.grad.to_array() == [f64(4), 6]
	assert c.len() > 0, 'retained graph must stay in the context'

	loss.backprop_retain()!
	// Retained passes accumulate like repeated backprop without zeroing.
	assert input.grad.to_array() == [f64(8), 12]
}

fn test_backprop_retain_rejects_unlinked_variable() ! {
	c := ctx[f64]()
	input := c.variable(vtl.from_array([f64(2)], [1])!, requires_grad: true)
	_ = input.multiply(input)!
	unlinked := c.variable(vtl.from_array([f64(1)], [1])!, requires_grad: true)
	mut target := unlinked
	target.backprop_retain() or {
		assert err.msg().contains('not in the context graph')
		return
	}
	assert false, 'unlinked variable should be rejected'
}

fn test_backprop_retain_resets_transposed_intermediate_gradients() ! {
	c := ctx[f64]()
	x := c.variable(vtl.from_array([f64(1), 2, 3, 4, 5, 6], [2, 3])!, requires_grad: true)
	t := x.transpose_op([1, 0])!
	mut loss := t.multiply(t)!.sum()!

	loss.backprop_retain()!
	assert x.grad.to_array() == [f64(2), 4, 6, 8, 10, 12]

	loss.backprop_retain()!
	assert x.grad.to_array() == [f64(4), 8, 12, 16, 20, 24]
}

fn test_fill_gradient_handles_non_contiguous_and_offset_targets() ! {
	backing := vtl.ones[f64]([3, 2])
	mut transposed := backing.transpose([1, 0])!
	assert !transposed.is_row_major_contiguous()
	fill_gradient[f64](mut transposed, 0.0)
	assert transposed.to_array() == [f64(0), 0, 0, 0, 0, 0]
	assert backing.to_array() == [f64(0), 0, 0, 0, 0, 0]

	offset_backing := vtl.ones[f64]([3, 2])
	mut sliced := offset_backing.slice([1, 3], [0, 2])!
	fill_gradient[f64](mut sliced, 5.0)
	assert sliced.to_array() == [f64(5), 5, 5, 5]
	assert offset_backing.to_array() == [f64(1), 1, 5, 5, 5, 5]
}
