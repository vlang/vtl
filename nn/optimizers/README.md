# Neural network optimizers

VTL optimizers update `autograd.Variable[T]` parameters after a loss has been
backpropagated. Construct an optimizer, register the model layers once with
`build_params`, then call `update()` after each `backprop()`.

```v ignore
mut optimizer := optimizers.radam_optimizer[f32](learning_rate: 0.001)
optimizer.build_params(model.info.layers)
loss.backprop()!
optimizer.update()!
```

`step_group_learning_rates` advances a scheduler across parameter groups. It
computes and validates every group's new rate before applying any of them, and
an apply callback writes each rate to the concrete optimizer. Pass each group's
fixed base rate (not its already-decayed current rate) and an absolute training
step: schedulers such as `StepLR.next_lr` include the cumulative decay exponent,
so feeding them a decayed rate would compound the decay on consecutive steps.
Retain the base rates across calls, as PyTorch does.

See the [optimizer tutorial](../../docs/TUTORIAL_OPTIMIZERS.md) for end-to-end
training examples and [neural network tutorial](../../docs/TUTORIAL_NEURAL_NETWORKS.md)
for `Sequential` models.

## Optimizers

| Constructor | Defaults | Notes |
|-------------|----------|-------|
| `sgd[T](...)` | LR 0.001, momentum 0 | SGD with optional momentum, dampening, coupled weight decay, and Nesterov |
| `adagrad[T](...)` | Learning rate 0.01 | Accumulates squared gradients |
| `rmsprop[T](...)` | Learning rate 0.001 | Exponential squared-gradient average |
| `adam_optimizer[T](...)` | LR 0.001, β₁ 0.9, β₂ 0.999 | Adam with bias correction; existing CUDA/Vulkan acceleration |
| `adamw[T](...)` | LR 0.001, decay 0.01 | Adam with decoupled weight decay |
| `nadam_optimizer[T](...)` | LR 0.002, β₁ 0.9, β₂ 0.999, momentum decay 0.004 | Dozat momentum schedule; f32/f64 CPU paths |
| `radam_optimizer[T](...)` | LR 0.001, β₁ 0.9, β₂ 0.999 | Rectified Adam variance estimate; f32 and f64 CPU paths |

`SgdOptimizerConfig` follows the SGD options `momentum`, `dampening`,
`weight_decay`, and `nesterov`. The first momentum buffer is initialized from
the regularized gradient, as in PyTorch; dampening applies on later updates.
Nesterov requires positive momentum and zero dampening.

NAdam and RAdam configuration structs accept `weight_decay` (default `0`).
Set `decoupled_weight_decay: true` to apply decay directly to parameter values,
without adding it to the gradient or moment estimates. NAdam additionally accepts
`momentum_decay` (default `0.004`).

Non-finite gradients are not sanitized, matching PyTorch: a NaN gradient turns
the parameter into NaN and an infinite gradient yields a non-finite parameter.
A zero gradient leaves the parameter unchanged. `non_finite_gradient_test.v`
pins this behavior for SGD, Adam, AdamW, and RMSProp.

## Learning-rate schedulers

`StepLR`, `MultiStepLR`, `ExponentialLR`, `CosineAnnealingLR`,
`CosineAnnealingWarmRestarts`, `LinearLR`, `PolynomialLR`, `ConstantLR`,
`CyclicLR`, `OneCycleLR`, and
`ReduceLROnPlateau` update learning rates by epoch or minibatch step.
`MultiStepLR` applies one decay for each milestone, including duplicate
milestones. `LinearLR` interpolates between two factors, while `PolynomialLR`
decays to zero over a fixed number of steps. `ConstantLR` scales the base rate
for a fixed number of steps, then restores it.
`CosineAnnealingWarmRestarts` resets to the base rate after each cosine cycle,
with optional geometric growth of cycle lengths.
`OneCycleLR` uses minibatch steps
to ramp from `max_lr / div_factor` to `max_lr`, then anneal to
`max_lr / (div_factor * final_div_factor)`. It supports cosine or linear
annealing, an optional three-phase curve, and inverse momentum cycling with
configurable bounds. `next_momentum(step)` returns the value for the caller to
apply; set `cycle_momentum: false` to disable it. The defaults (`0.85` and
`0.95`) match PyTorch. Optimizer mutation and parameter groups are not
implemented. Its constructor returns an error for negative `max_lr`,
nonpositive `total_steps` or division factors, `pct_start` outside `(0, 1)`, or
invalid momentum bounds.
`ReduceLROnPlateau.step(current_lr, metric)` consumes the monitored value and
tracks the best metric, with `min` or `max` mode and absolute or relative
thresholds. It supports `patience`, `cooldown`, `min_lr`, and `epsilon` and
returns the rate for the caller to apply. `try_reduce_lr_on_plateau` reports
invalid configuration; the original `next_lr(current_lr, step, metric_delta)`
remains available for callers that already calculate metric deltas.

Versioned model training checkpoints support all seven built-in optimizers:
SGD, AdaGrad, RMSProp, Adam, AdamW, NAdam, and RAdam. The NAdam checkpoint
preserves its scheduled momentum product and step; RAdam preserves the step
used by variance rectification. See the [model checkpoint API](../models/README.md)
for the save/load methods and their limits.

`CyclicLR` provides triangular, triangular2, and exp_range amplitude policies
with independently configurable rise and fall durations. It also computes the
inverse momentum curve through `next_momentum(step)` by default; set
`cycle_momentum: false` to disable it. The returned momentum is a value for the
caller to apply. Supply `scale_fn` to define a custom cycle amplitude and set
`scale_mode` to `.cycle` (the default) or `.iterations` to choose whether the
callback receives a one-based cycle number or the zero-based minibatch step,
respectively. Optimizer mutation and parameter groups are not implemented.

```v ignore
import vtl.nn.optimizers

fn decay_by_cycle(cycle int) f64 {
	return 1.0 / f64(cycle + 1)
}

scheduler := optimizers.cyclic_lr[f64](optimizers.CyclicLRConfig{
	base_lr:      0.001
	max_lr:       0.01
	step_size_up: 100
	scale_fn:     decay_by_cycle
})!
lr := scheduler.next_lr(0.001, 150)
```

## NAdam

NAdam incorporates Nesterov momentum into Adam. It uses the scheduled momentum
coefficient `μ_t = β₁(1 - 0.5 × 0.96^(t × momentum_decay))` and the corresponding
bias-corrected look-ahead estimate. Its defaults follow PyTorch's NAdam API.

```v ignore
mut optimizer := optimizers.nadam_optimizer[f64](
	learning_rate: 0.002
	momentum_decay: 0.004
)
```

## RAdam

RAdam rectifies the adaptive variance once its running estimate is reliable. It
uses the unrectified bias-corrected momentum during early steps and the
rectification factor after `rho_t > 5`, matching PyTorch's threshold and
epsilon placement.

```v ignore
mut optimizer := optimizers.radam_optimizer[f64](
	learning_rate: 0.001
	weight_decay: 0.01
	decoupled_weight_decay: true
)
```

## Validation

Run commands from the V module workspace, outside this repository:

```sh
cd ~/.vmodules
systemd-run --user --scope --quiet --property=MemoryMax=768M \
  --property=MemorySwapMax=0 --setenv=VJOBS=2 -- \
  v test ./vtl/nn/optimizers
systemd-run --user --scope --quiet --property=MemoryMax=768M \
  --property=MemorySwapMax=0 --setenv=VJOBS=2 -- \
  v -prod test ./vtl/nn/optimizers
```

To run just the scheduler-step tests from the same V module workspace:

```sh
cd ~/.vmodules
VJOBS=1 v -cc gcc test ./vtl/nn/optimizers/scheduler_step_test.v
```

Use the `vtl/...` path from the module workspace (install the checkout as
`~/.vmodules/vtl` first). Invoking the same file by its in-repository path
(`nn/optimizers/scheduler_step_test.v`) from the checkout root is not a
supported invocation: V then treats the checkout itself as the imported `vtl`
module, and generated C can reference undefined `vtl__storage__CpuStorage_*`
types (or fail to resolve the `vtl` imports) before any test executes.

In constrained environments, run each command under a systemd scope with an
appropriate `MemoryMax`.
