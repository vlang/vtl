module graph_test

import math
import vtl
import vtl.graph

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
