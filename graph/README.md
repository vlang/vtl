# Replayable execution plans

`vtl.graph` is an explicit, replayable execution-plan slice for
[#740](https://github.com/vlang-science/vtl/issues/740). It does not auto-capture
eager calls; callers record the supported operations once and replay them for
repeated workloads.

```v ignore
mut plan := graph.new_plan[f64]([1024])!
plan.add_scalar(1.0)!
plan.multiply_scalar(0.5)!
plan.optimize()
output := plan.run(input)!
```

- `Plan[T]` is bound to a fixed input shape; `run` validates shape before
  replay and matches the equivalent eager scalar operations.
- Supported steps are `add_scalar` and `multiply_scalar`.
- `optimize()` groups adjacent same-kind steps into one replay step (additions
  sum, multiplications multiply for inspection) and reports how many steps were
  removed. The original per-step scalars stay in replay order.
- `run` calls the shared `vtl.fused_scalar_chain` kernel: it allocates one
  output tensor and updates it in place. The eager `*_scalar_promoted` helpers
  allocate a new tensor (and scalar tensor) per operation, so fused replay
  removes those intermediate allocations while preserving per-step casts and
  floating-point rounding.
- `forward_variable` replays a plan on an `autograd.Variable` for inference and
  returns a fresh non-grad variable on the same context. Gradient-aware capture
  stays on the eager autograd path.
- `plan_layer` wraps a plan as a `vtl.nn` layer (no trainable parameters), so a
  plan can be used in `Sequential` via `sequential_from_ctx_with_layers`.

Benchmark (build with `-prod`, then run the binary):

```sh
v -prod -o graph_plan_bench benchmarks/graph_plan_bench.v
./graph_plan_bench
```

It reports eager vs fused replay time for 64 scalar operations over a `[1024]`
tensor; one measured `-prod` run on this host gave `eager=175ms fused_plan=12ms`
(14.58x, 200 reps). That is one machine, shape and operation chain, not general
parity.

Run the focused tests with:

```sh
v test tests/graph/plan_test.v
```
