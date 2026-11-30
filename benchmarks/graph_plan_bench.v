// Fused plan replay vs eager scalar chains. Build with `v -prod` and run the
// resulting binary separately (see graph/README.md).
import time
import vtl
import vtl.graph

const bench_reps = 200
const bench_steps = 64
const bench_width = 1024

fn eager_scalar_chain(input &vtl.Tensor[f64], scalars []f64) !&vtl.Tensor[f64] {
	mut current := input
	for scalar in scalars {
		current = vtl.add_scalar_promoted[f64, f64, f64](current, scalar)!
	}
	return current
}

fn main() {
	mut values := []f64{len: bench_width}
	for i in 0 .. bench_width {
		values[i] = f64(i)
	}
	input := vtl.from_array(values, [bench_width])!
	mut scalars := []f64{len: bench_steps}
	for i in 0 .. bench_steps {
		scalars[i] = 1.0 + f64(i) * 0.001
	}
	mut plan := graph.new_plan[f64]([bench_width])!
	for scalar in scalars {
		plan.add_scalar(scalar)!
	}
	removed := plan.optimize()

	// Warm up both paths before timing.
	for _ in 0 .. 5 {
		_ = plan.run(input)!
		_ = eager_scalar_chain(input, scalars)!
	}
	eager_start := time.now()
	for _ in 0 .. bench_reps {
		_ = eager_scalar_chain(input, scalars)!
	}
	eager_elapsed := time.now() - eager_start
	plan_start := time.now()
	for _ in 0 .. bench_reps {
		_ = plan.run(input)!
	}
	plan_elapsed := time.now() - plan_start

	println('shape=[${bench_width}] steps=${bench_steps} reps=${bench_reps} fused_steps_removed=${removed}')
	println('eager=${eager_elapsed} fused_plan=${plan_elapsed} speedup=${f64(eager_elapsed.microseconds()) / f64(plan_elapsed.microseconds()):.2f}x')
}
