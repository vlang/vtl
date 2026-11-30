module graph_test

import math
import vtl
import vtl.autograd
import vtl.graph
import vtl.nn.models

fn test_plan_matches_eager_scalar_chain() ! {
	input := vtl.from_array([f64(1), 2, 3], [3])!
	mut plan := graph.new_plan[f64]([3])!
	plan.add_scalar(2.0)!
	plan.multiply_scalar(3.0)!
	assert plan.step_count() == 2

	expected := vtl.multiply_scalar_promoted[f64, f64, f64](vtl.add_scalar_promoted[f64, f64, f64](input, 2.0)!, 3.0)!
	assert plan.run(input)!.to_array() == expected.to_array()
	assert plan.run(input)!.to_array() == [f64(9), 12, 15]
}

fn test_optimize_fuses_adjacent_steps() ! {
	input := vtl.from_array([f64(1), 2], [2])!
	mut plan := graph.new_plan[f64]([2])!
	plan.add_scalar(2.0)!
	plan.add_scalar(3.0)!
	plan.multiply_scalar(4.0)!
	plan.multiply_scalar(5.0)!

	before := plan.run(input)!
	assert plan.optimize() == 2
	assert plan.step_count() == 2
	assert plan.steps_copy()[0].kind == .add_scalar
	assert plan.steps_copy()[0].value == 5.0
	assert plan.steps_copy()[1].kind == .multiply_scalar
	assert plan.steps_copy()[1].value == 20.0
	assert plan.run(input)!.to_array() == before.to_array()
}

fn test_optimize_keeps_long_scalar_group_order() ! {
	input := vtl.from_array([f64(0)], [1])!
	mut plan := graph.new_plan[f64]([1])!
	for i in 1 .. 101 {
		plan.add_scalar(f64(i))!
	}
	before := plan.run(input)!.to_array()
	assert plan.optimize() == 99
	steps := plan.steps_copy()
	assert steps.len == 1
	assert steps[0].values.len == 100
	for i, value in steps[0].values {
		assert value == f64(i + 1), 'scalar ${i} out of replay order'
	}
	assert steps[0].value == 5050.0
	assert plan.run(input)!.to_array() == before
}

fn test_plan_validates_input_shape() ! {
	input := vtl.from_array([f64(1), 2], [2])!
	plan := graph.new_plan[f64]([3])!
	plan.run(input) or {
		assert err.msg().contains('does not match plan shape')
		return
	}
	assert false, 'shape mismatch should be rejected'
}

fn test_plan_rejects_non_finite_scalars() ! {
	mut plan := graph.new_plan[f64]([1])!
	plan.add_scalar(math.nan()) or {
		assert err.msg().contains('must be finite')
		return
	}
	assert false, 'NaN scalar should be rejected'
}

fn test_plan_rejects_invalid_shape() ! {
	graph.new_plan[f64]([]) or {
		assert err.msg().contains('at least one dimension')
		return
	}
	assert false, 'scalar shape should be rejected'
}

fn test_optimize_preserves_floating_point_evaluation_order() ! {
	input := vtl.from_array([f64(1e16)], [1])!
	expected := vtl.add_scalar_promoted[f64, f64, f64](vtl.add_scalar_promoted[f64, f64, f64](input,
		-1e16)!, 1.0)!
	assert expected.to_array() == [f64(1)], 'eager chain should be [1], got ${expected.to_array()}'

	mut plan := graph.new_plan[f64]([1])!
	plan.add_scalar(-1e16)!
	plan.add_scalar(1.0)!
	before := plan.run(input)!.to_array()
	assert before == expected.to_array(), 'unfused plan should match eager chain'
	assert plan.optimize() == 1
	after := plan.run(input)!.to_array()
	assert after == before, 'fusion changed floating-point order: got ${after}, want ${before}'
}

fn test_optimize_preserves_per_step_scalar_cast() ! {
	input := vtl.from_array([int(10)], [1])!
	mut plan := graph.new_plan[int]([1])!
	plan.add_scalar(0.75)!
	plan.add_scalar(0.75)!
	before := plan.run(input)!.to_array()
	assert before == [int(10)], 'each 0.75 should cast to 0, got ${before}'
	assert plan.optimize() == 1
	after := plan.run(input)!.to_array()
	assert after == before, 'fusion changed per-step scalar cast: got ${after}, want ${before}'
}

fn test_forward_variable_matches_tensor_replay() ! {
	ctx := autograd.ctx[f64]()
	input := vtl.from_array([f64(1), 2, 3], [3])!
	input_var := ctx.variable(input, requires_grad: false)
	mut plan := graph.new_plan[f64]([3])!
	plan.add_scalar(2.0)!
	plan.multiply_scalar(3.0)!

	from_variable := plan.forward_variable(input_var)!
	assert !from_variable.requires_grad
	assert from_variable.context == ctx
	assert from_variable.value.to_array() == plan.run(input)!.to_array()
}

fn test_plan_layer_runs_in_sequential() ! {
	ctx := autograd.ctx[f64]()
	input := vtl.from_array([f64(1), 2], [2])!
	mut plan := graph.new_plan[f64]([2])!
	plan.add_scalar(2.0)!
	plan.multiply_scalar(3.0)!
	plan.optimize()
	mut model := models.sequential_from_ctx_with_layers[f64](ctx, [graph.plan_layer[f64](plan)])
	model.info.layer_types[0] = 'PlanLayer'
	output := model.forward(ctx.variable(input, requires_grad: false))!
	assert output.value.to_array() == plan.run(input)!.to_array()
	assert output.value.to_array() == [f64(9), 12]
}

fn test_fused_kernel_matches_eager_scalar_order() ! {
	input := vtl.from_array([f64(1e16)], [1])!
	ops := [vtl.FusedScalarOp.add_scalar, vtl.FusedScalarOp.add_scalar]
	scalars := [-1e16, 1.0]
	expected := vtl.add_scalar_promoted[f64, f64, f64](vtl.add_scalar_promoted[f64, f64, f64](input, -1e16)!, 1.0)!
	assert vtl.fused_scalar_chain(input, ops, scalars)!.to_array() == expected.to_array()

	int_input := vtl.from_array([int(10)], [1])!
	int_ops := [vtl.FusedScalarOp.add_scalar, vtl.FusedScalarOp.add_scalar]
	assert vtl.fused_scalar_chain(int_input, int_ops, [0.75, 0.75])!.to_array() == [int(10)]
}
