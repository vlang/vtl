# Replayable execution plans

`vtl.graph` is an explicit, replayable execution-plan slice for
[#740](https://github.com/vlang/vtl/issues/740). It does not auto-capture
eager calls; callers record the supported operations once and replay them for
repeated workloads.

```v
mut plan := graph.new_plan[f64]([1024])!
plan.add_scalar(1.0)!
plan.multiply_scalar(0.5)!
plan.optimize()
output := plan.run(input)!
```

- `Plan[T]` is bound to a fixed input shape; `run` validates shape before
  replay and matches the equivalent eager scalar operations.
- Supported steps are `add_scalar` and `multiply_scalar`.
- `optimize()` fuses adjacent same-kind steps into one replay step (additions
  sum, multiplications multiply for inspection) and reports how many steps were
  removed; replay still applies the original scalars in order, preserving
  per-step casts and floating-point rounding.
- `steps_copy()` exposes the recorded plan for inspection.

This is pure-tensor only. Autograd variables, reductions, matrix operations,
device dispatch, and fusion across mixed operation kinds are not supported and
must stay on the eager path; they remain tracked in #740.

Run the focused tests with:

```sh
v test tests/graph/plan_test.v
```
