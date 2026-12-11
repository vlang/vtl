# PyTorch Feature Parity

VTL aims to become a strong V-native alternative for tensor computing and
machine learning. This tracker compares VTL's documented public surface with
the major capability groups in the [PyTorch API reference](https://docs.pytorch.org/docs/stable/pytorch-api.html).
It is a work list, not a claim that VTL currently matches PyTorch's breadth,
performance, or ecosystem.

## Open implementation issues

| Capability                                                               | Issue                                                                                                            |
|--------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------|
| OpenCL compute and neural-network dispatch                               | [#750](https://github.com/vlang-science/vtl/issues/750)                                                          |
| Vulkan activation residency across sequential layers                     | [#797](https://github.com/vlang-science/vtl/issues/797)                                                          |
| Tensor semantics; dtype and device model                                 | [#731](https://github.com/vlang-science/vtl/issues/731), [#732](https://github.com/vlang-science/vtl/issues/732) |
| Higher-order autograd                                                    | [#733](https://github.com/vlang-science/vtl/issues/733)                                                          |
| Functional tensor transforms such as `vmap`                              | [#784](https://github.com/vlang-science/vtl/issues/784)                                                          |
| Stacked recurrent APIs; custom module state                              | [#734](https://github.com/vlang-science/vtl/issues/734), [#735](https://github.com/vlang-science/vtl/issues/735) |
| Optimizer/scheduler parity                                               | [#736](https://github.com/vlang-science/vtl/issues/736)                                                          |
| Device-resident CUDA optimizer state and updates                         | [#758](https://github.com/vlang-science/vtl/issues/758)                                                          |
| INT8 quantization and inference kernels                                  | [#792](https://github.com/vlang-science/vtl/issues/792)                                                          |
| Data transforms and scalable loading                                     | [#737](https://github.com/vlang-science/vtl/issues/737), [#738](https://github.com/vlang-science/vtl/issues/738) |
| Checkpoint migration and safe loading                                    | [#739](https://github.com/vlang-science/vtl/issues/739)                                                          |
| Graph execution and memory profiling                                     | [#740](https://github.com/vlang-science/vtl/issues/740), [#741](https://github.com/vlang-science/vtl/issues/741) |
| Distributed training and mixed precision                                 | [#742](https://github.com/vlang-science/vtl/issues/742)                                                          |
| Interoperability and deployment                                          | [#743](https://github.com/vlang-science/vtl/issues/743)                                                          |
| Sparse formats beyond CPU COO/CSR containers (CSC, arithmetic, autograd) | [#746](https://github.com/vlang-science/vtl/issues/746)                                                          |
| In-process tensor buffer interoperability                                | [#748](https://github.com/vlang-science/vtl/issues/748)                                                          |
| Matched VTL/PyTorch performance benchmarks                               | [#771](https://github.com/vlang-science/vtl/issues/771)                                                          |

## Capability matrix

### Tensor operations

**VTL today:** Generic tensors, broadcasting, indexing, reductions, statistics,
FFT, and VSL-backed linear algebra. See the [NumPy parity tracker](./NUMPY_PARITY.md).

`Tensor.masked_scatter` and `Variable.masked_scatter` support broadcastable
masks, sequential source consumption, and autograd for selected source values.
`vtl.roll` matches circular flattened and axis-wise shifts;
`Variable.roll` and `Variable.roll_shifts` propagate gradients with inverse
shifts. `Variable.rot90`, `Variable.rot90_k`, and `Variable.rot90_axes` rotate
tensor planes and propagate gradients through the inverse rotation.
`Variable.flip` propagates gradients through the self-inverse axis reversal.
`Variable.repeat` and `Variable.repeat_axis` sum gradients across copies.
`Variable.tile` reduces gradients from each repeated block to the input.
`Variable.pad` routes gradients according to its constant, edge, wrap, reflect,
or symmetric boundary mode. `Tensor.view` shares storage, while `Tensor.clone`
returns an owning contiguous copy preserving logical values, shape, and memory
format: non-contiguous views are materialized with recalculated contiguous
strides rather than duplicated source strides.

A first operator-semantics audit covers `reshape`, `transpose`, `unsqueeze`,
and `squeeze` with contract tests and a documented `squeeze` axis-clamping
difference; see [operator semantics](./OPERATOR_SEMANTICS.md) and
[#731](https://github.com/vlang-science/vtl/issues/731).

**Next:** Audit operator coverage and semantics against `torch.Tensor`, including
dtype promotion, scalar behavior, strides, views, in-place operations, and error
cases.

### Dtypes and devices

**VTL today:** V supports multiple numeric types; optional CUDA and Vulkan paths
exist for selected operations. Root `vtl` provides device naming and
capability helpers (`parse_device`, `DeviceRef`, `device_candidates`) with
private fields and validated ordinals; `compiled()` uses the same build flags
as the `Tensor.cuda`/`vulkan`/`vcl` transfer paths (OpenCL/VCL is `-d vcl`),
and `ensure_available()` also rejects ordinals beyond the runtime device count.
This keeps device concepts beside tensor and dtype concepts in one namespace;
see [#732](https://github.com/vlang-science/vtl/issues/732). OpenCL currently covers
tensor transfer and a small `add_scalar` smoke path. The
[OpenCL matrix](OPENCL.md) records the operation/dtype matrix, and root-`vtl`
capability checks turn unsupported requests into explicit errors instead of
silent CPU fallback; broader compute and neural-network dispatch are tracked in
[#750](https://github.com/vlang-science/vtl/issues/750).

**Next:** Define consistent dtype promotion on top of the device naming and
capability model landed in [#917](https://github.com/vlang-science/vtl/pull/917). Broaden
backend coverage and test transfers, mixed precision, and device-specific
behavior.

VTL now has opt-in signed INT8 affine per-tensor/per-channel conversion,
min/max calibration observers, and an f32-output quantized CPU Linear operator
plus an NCHW/OIHW CPU Conv2D operator and forward-only Linear/Conv2D weight
conversion helpers in `vtl.quantization`. Experimental CUDA inference is
available for Linear and Conv2D through cuBLAS; CUDA Linear can retain weights,
while CUDA Conv2D currently uses a one-shot path. Whole-model `Sequential` INT8
conversion landed in [#924](https://github.com/vlang-science/vtl/pull/924). Additional accelerator coverage
and performance parity remain open in
[#792](https://github.com/vlang-science/vtl/issues/792).

### Autograd

**VTL today:** Reverse-mode differentiation for supported tensor operations,
including cumulative sum and product, selected neural-network layers, and
differentiable multi-axis sum and mean reductions (`Variable.sum_along_axes`
and `Variable.mean_along_axes`; implemented in [#753](https://github.com/vlang-science/vtl/issues/753)).
Floating-point `Variable.remainder` also propagates gradients to both operands,
reduces broadcast gradients to their input shapes, and follows PyTorch's
`floor(a / b)` divisor-gradient convention at exact multiples.

`vtl.vmap` and `vtl.autograd.vmap` provide composable CPU transforms for mapping
tensor or differentiable-variable functions over an input axis, with
negative-axis support, output-axis insertion relative to the callback result,
shape validation, and functions that return either vectors or scalar-shaped
tensors. They intentionally do not yet transform module state or randomness.
`autograd.jacobian` returns analytic derivatives with shape
`output_shape + input_shape` by re-evaluating the callback on a fresh graph for
each output element; see [#784](https://github.com/vlang-science/vtl/issues/784). It is
correct but not vectorized and does not transform module state or randomness.

`autograd.jvp` computes a Jacobian-vector product by evaluating each output
element on a fresh graph and contracting the resulting rows with the tangent;
see [#784](https://github.com/vlang-science/vtl/issues/784). It is analytic but not
vectorized and does not transform module state or randomness.
`autograd.vjp`, `autograd.value_and_grad`, and `autograd.grad` provide
reverse-mode vector-Jacobian products and scalar gradient transforms in
isolated contexts cleared on return without mutating the caller's graph or
`input.grad`.

`Variable.zero_grad`, `Context.clear_graph`, `Context.len`, `with_grad`, and
`no_grad` provide explicit graph lifecycle and gradient-tracking controls;
see [#733](https://github.com/vlang-science/vtl/issues/733).

**Next:** Expand operation coverage and add gradient APIs comparable to
`torch.autograd`, including higher-order gradients and saved-tensor hooks where
feasible. `Variable.backprop_retain()` now runs a backward pass without
consuming the graph: intermediate gradients are reset in place and leaf
gradients accumulate across passes, matching retained-graph semantics. The
analytic `jacobian` and `jvp` transforms
landed in [#919](https://github.com/vlang-science/vtl/pull/919) and
[#932](https://github.com/vlang-science/vtl/pull/932), `vjp`/`grad`/`value_and_grad`
are implemented in `autograd/functional_vjp.v`, and graph lifecycle controls
landed in [#920](https://github.com/vlang-science/vtl/pull/920).

### Neural-network modules

**VTL today:** `Sequential`, common activations, linear, convolutional
(including CPU `conv_transpose1d` and `conv_transpose2d` with autograd), padding
and pooling (`pad1d`/`pad2d`/`pad3d`, `avgpool1d`/`avgpool2d`/`avgpool3d`,
`maxpool1d`/`maxpool2d`/`maxpool3d`, and fixed-output `adaptive_avgpool1d`/
`adaptive_avgpool2d`/`adaptive_avgpool3d` and `adaptive_maxpool1d`/
`adaptive_maxpool2d`/`adaptive_maxpool3d`), recurrent, attention, and
normalization layers. Typed CPU LSTM layers support
stacked hidden/cell state through `forward_with_state`; the typed
`BidirectionalLSTMLayer` composes two stacked directions and concatenates their
outputs on the feature axis, with each direction owning half of the hidden
size; `layers.bidirectional_lstm_layer(...)` wraps it as a `types.Layer[T]` for
`Sequential` composition and optimizer parameter registration; see
[#734](https://github.com/vlang-science/vtl/issues/734). `StackedGRULayer` and
`BidirectionalGRULayer` (`layers.stacked_gru_layer(...)` and
`layers.bidirectional_gru_layer(...)`) extend GRU with multi-layer stacking,
`forward_with_state`, and bidirectional concatenation using the canonical
`[batch, sequence, features]` layout (plus `forward_seq_first` helpers);
matching `BidirectionalLSTMLayer`, `BidirectionalGRULayer.hidden_size` is the
total concatenated even width across both directions (unlike PyTorch's
per-direction width). Single-layer `GRULayer` (`Sequential.gru`) retains its
existing `[sequence, batch, features]` default alongside `forward_batch_first`
and `forward_batch_first_with_state` for `[batch, sequence, features]` input.
See the [NN tutorial](./TUTORIAL_NEURAL_NETWORKS.md).

The listed padding, pooling, and transposed-convolution layer wrappers execute
on CPU with CPU autograd. Their presence in `Sequential` does not imply CUDA,
Vulkan, or OpenCL dispatch; accelerator support must be verified per backend
and operation.

GroupNorm supports channel-first `[batch, channels, ...]` inputs, per-channel
affine parameters, and CPU input/parameter gradients. RMSNorm normalizes trailing
dimensions by their root mean square and supports optional per-element weights.
Both are available as layers and in `Sequential`, with CPU autograd; device
kernels and broader module parity remain separate work.

`BatchNorm2D` normalizes `[batch, channels, height, width]` inputs per channel
with train/eval modes, running statistics (the running variance uses the
unbiased batch variance, as in PyTorch), optional affine parameters, and CPU
autograd for input, gamma and beta. It is available as a layer and in
`Sequential` via `batchnorm2d`, closing the BatchNorm2d gap next to the
existing `BatchNorm1D`. `BatchNorm3D` provides the same contract for
`[batch, channels, depth, height, width]` inputs via `batchnorm3d`.
Device kernels for batch normalization remain separate work.

`Sequential.gru` can be called repeatedly to compose a stack of single-layer
GRUs, each with a zero initial hidden state. This composes stacked forward
passes but does not expose PyTorch's single-module `num_layers` or stacked
hidden-state contract.

**Next:** Add recurrent dropout and variable-length packed sequences. The
bidirectional LSTM, stacked GRU, and bidirectional GRU layers are already
available (see above). `Sequential`
supports `train()`/`eval()` behavior for Dropout, BatchNorm1D, BatchNorm2D and
BatchNorm3D (mode propagation and running-statistics behavior are covered by
`nn/models/sequential_normalization_test.v`); LayerNorm, GroupNorm and RMSNorm
have no training-dependent statistics, matching PyTorch. The new
`nn.types.Module[T]` state registry supports named parameter and buffer
registration, recursive dotted-name traversal, duplicate-name validation, and
cycle rejection. Attach it to a callback-backed `Layer[T]` with
`layer_with_module_state` to expose registered parameters to existing optimizer
builders and propagate train/eval state recursively. A higher-level custom
forward API, custom-module checkpoint serialization, and a complete
train/round-trip example remain open. Stateful LSTM/GRU entry points are
available today, but do not imply parity with the full `torch.nn` recurrent
API or CUDA backward.

### Losses and optimizers

**VTL today:** Common classification and regression losses and optimizers, with
CPU training and experimental GPU paths. Learning-rate schedulers include
`StepLR`, `MultiStepLR`, `ExponentialLR`, `CosineAnnealingLR`,
`CosineAnnealingWarmRestarts`, `LinearLR`, `PolynomialLR`, `ConstantLR`,
`CyclicLR`, `OneCycleLR`, and
`ReduceLROnPlateau`. `OneCycleLR` implements the learning-rate curve (cosine or
linear, two or three phases) and inverse momentum cycling with configurable
bounds. `CyclicLR` includes
the triangular, triangular2, and exp_range policies and computes the inverse
momentum curve with configurable bounds. Unlike PyTorch, VTL returns that
momentum value for the caller to apply; it does not mutate optimizer state.
`CyclicLR` accepts a custom scale callback that receives the cycle number or
minibatch step, selected by `scale_mode`; cycle callbacks use the same one-based
cycle count as PyTorch.
`SgdOptimizer` supports coupled weight decay, momentum, dampening, and Nesterov
updates, including PyTorch's first-step momentum-buffer initialization.
Gradient clipping includes global L2 clipping and a configurable global
p-norm entry point (including zero-count and positive-infinity norms), which
return the pre-clipping norm, plus element-wise value clipping with a
non-negative limit. Both update
trainable gradients in place; norm clipping supports f32/f64 gradients and
rejects non-finite values. Optimizer integration and PyTorch's foreach/device
behavior remain gaps.
For CUDA Adam, `VTL_CUDA_OPTIMIZER_RESIDENT=1` keeps moments on the device
between steps and mirrors updated parameters to the CPU `Variable` each step;
`optimizers.sync_optimizer_state_f64` is the explicit checkpoint sync (only for
initialized slots), tracked in [#758](https://github.com/vlang-science/vtl/issues/758).
`get_total_grad_norm` computes the norm without mutation, and
`clip_grads_with_norm` applies a previously computed norm, matching the split
offered by PyTorch's `get_total_norm` and `clip_grads_with_norm_` APIs.
`ReduceLROnPlateau.step(current_lr, metric)` tracks the best metric and supports
PyTorch-style min/max modes, relative/absolute thresholds, patience, cooldown,
minimum LR, and epsilon. It returns the next LR for the caller to apply.
All seven optimizers (`SgdOptimizer`, `AdamOptimizer`, `AdamWOptimizer`,
`RMSPropOptimizer`, `AdaGradOptimizer`, `NAdamOptimizer` and
`RAdamOptimizer`) now support PyTorch-style parameter groups through
`add_param_group`, each with its own learning rate and optimizer-specific
settings and independent state buffers (including per-group step counters
and NAdam momentum products); `set_group_learning_rate` is the scheduler
integration point. `step_group_learning_rates(base_lrs, step, next_lr, apply)`
advances a scheduler across groups from each group's retained base rate and an
absolute training step, validating every computed rate before any group is
updated. Absolute-step callbacks such as `StepLR.next_lr` carry their cumulative
decay exponent, so a decayed current rate must not be passed back in; doing so
compounds the decay between milestones.

`nll_loss` supports weighted class-index and one-hot/soft targets, mean and sum
reductions, per-position `none` reduction, and `ignore_index` for class-index
targets. Weighted class-index means divide by the sum of non-ignored target
weights; soft-target means divide by the number of samples.
`nll_loss_indices` accepts `Tensor[int]` targets; the regular generic loss also
accepts same-type integer-valued target tensors. Both APIs accept unbatched
`[C]` log-probabilities with a scalar class-index target and batched
`[N, C, ...]` inputs with spatial dimensions after the class axis. Unbatched
`reduction: 'none'` returns a scalar, and all reductions propagate gradients.

`cross_entropy_loss_with_options` supports optional class weights,
`ignore_index`, and `none`, `mean`, or `sum` reductions for unbatched `[C]` or
batched/spatial `[N, C, ...]` logits. `cross_entropy_loss_indices` accepts
`Tensor[int]` targets; the generic loss accepts same-type integer-valued targets
or matching one-hot/soft targets. Weighted class-index means divide by the sum
of non-ignored target weights; soft-target means divide by the number of samples.
`label_smoothing` mixes targets with the uniform class distribution. All paths
propagate gradients.

**Next:** Audit formulas, defaults, reduction modes, sparse gradients, and
numerical behavior against `torch.nn` and `torch.optim`. Parameter groups are
implemented for all current optimizers. Scheduler integration and remaining
backend differences are tracked in [#736](https://github.com/vlang-science/vtl/issues/736).

### Data pipeline

**VTL today:** A tensor-backed `DataLoader` batches rows and optional labels,
supports seeded shuffling, `drop_last`, and sequential, random, or subset-random
sample ordering through `new_with_sampler`. `WeightedRandomSampler` supports
weighted draws with or without replacement, and the tensor-backed
`vtl.datasets` API ships MNIST, IMDB, and CIFAR-10 loaders. Its defaults are
`batch_size: 32`, `shuffle: true`, and
`drop_last: true`; PyTorch's `DataLoader` defaults are `1`, `false`, and
`false`, respectively. `FixedBatchSampler` supports custom batch boundaries
and `drop_last`. `DataLoader.set_collate_fn`, `collated_batch`, and
`for_each_collated` support custom tensor collation from the selected source
rows and optional labels.
`vtl.datasets.TransformPipeline` composes fallible CPU tensor transforms in
order for individual samples or batches; custom collation can use it for batch
transforms. `new_prefetch_loader` adds a bounded single-worker queue with
deterministic batch order, positional error propagation, and drain-on-close;
pinned memory and multi-worker seeding remain tracked in
[#738](https://github.com/vlang-science/vtl/issues/738).
The dense tensor API returns feature and label tensors; it does not represent
arbitrary Python objects or nested sample structures. Iterable datasets,
worker processes, and pinned-memory loading remain unavailable.

**Next:** Add worker and process loading, streaming datasets, generator
injection, and stronger reproducibility controls. See the
[custom collation example](../examples/datasets_custom_collate/main.v) and the
[PyTorch data loading API](https://docs.pytorch.org/docs/stable/data.html)
when porting a pipeline; specify VTL loader options explicitly because its
defaults differ.

### Serialization

**VTL today:** NumPy `.npy`/`.npz` interchange and neural-network checkpoint
support. The versioned JSON checkpoint API saves model weights and training
metadata; Adam checkpoint helpers preserve configuration and moment buffers,
AdamW helpers preserve configuration and moment buffers, and SGD helpers
preserve configuration, momentum buffers, and first-step momentum
initialization state. RMSProp helpers preserve configuration and
squared-gradient buffers. AdaGrad helpers preserve configuration and accumulated
squared gradients. NAdam checkpoints preserve the scheduled momentum product;
RAdam checkpoints preserve the rectification step. Both persist configuration
and first/second moments.

`models.migrate_checkpoint` upgrades legacy (version 0) inference checkpoints
to the current schema and validates the result before use; `models.parse_map_location`
accepts only `cpu`, so accelerator remapping fails explicitly. The inference
checkpoint load path checks the location and migrates bytes in memory, so a
legacy payload can be loaded without writing a temporary file; see
[#739](https://github.com/vlang-science/vtl/issues/739).

Schema upgrades now run through a migration registry
(`models.CheckpointMigration`, `register_checkpoint_migration`,
`validate_checkpoint_migrations`, `migrate_checkpoint_with_migrations`):
steps chain in version order, and gaps, duplicates, overshoots,
non-advancing steps, and steps that do not set the version field fail
closed. `migrate_checkpoint` delegates to the default registry, whose only
built-in step remains v0→v1. Malformed and hostile payloads (empty or
non-object roots, negative/fractional/string versions, ambiguous
parameters, malformed layers, foreign formats, unknown fields) are
rejected with regression fixtures in `checkpoint_migration_test.v`.

**Next:** Register a step when a v2 schema lands, add device remapping to
accelerators, and extend hostile-payload fixtures to future versions.
PyTorch pickle compatibility is not implied.

### Compilation and execution

**VTL today:** Eager V execution with optional backend kernels. An opt-in CPU
profiler in `vtl.profiler` reports operation timing and peak/active bytes for
caller-attributed buffers; see
[#741](https://github.com/vlang-science/vtl/issues/741).

`vtl.graph.Plan` provides an explicit replayable elementwise plan with fixed
shape validation and adjacent-step fusion; see
[#740](https://github.com/vlang-science/vtl/issues/740). Replay shares the core
`vtl.fused_scalar_chain` kernel, which allocates one tensor instead of one per
operation. Plans expose `forward_variable` for autograd inference and
`plan_layer` for use in `vtl.nn.Sequential`; they are not automatic capture and
have no gradient-aware capture or device dispatch yet.

**Next:** Add graph capture or compilation, fusion beyond the adjacent elementwise
plans landed in [#922](https://github.com/vlang-science/vtl/pull/922), reusable-buffer
planning, in-kernel instrumentation, accelerator memory attribution, and
profiling examples before comparing with `torch.compile` or graph execution.

### Distributed and mixed precision

**VTL today:** VSL includes selected backend and MPI support; VTL's training
surface is primarily local. `vtl.amp.AutocastPolicy` stores a real `vtl.DType`,
validates it against `f32`/`f64`, and provides typed helpers that cast actual
`vtl.Tensor`/autograd inputs and run `la.matmul` at the selected compute dtype;
half-precision dtypes are rejected explicitly because VTL has no f16 tensor; see
[#742](https://github.com/vlang-science/vtl/issues/742).

`vtl.amp.GradScaler` provides backend-independent loss scaling, in-place
gradient unscaling with overflow detection, growth/backoff updates, and
checkpointable state; see
[#742](https://github.com/vlang-science/vtl/issues/742).

**Next:** Establish tensor and gradient synchronization, distributed optimizers,
kernel-level autocast integration, device-aware scaling, and multi-device
training contracts with dedicated tests.

### Ecosystem

**VTL today:** V-native documentation, tutorials, examples, and VSL integration.
`models.export_portable_weights` writes CPU Sequential parameters as `.npy`
files with a JSON manifest, and `models.load_portable_weights` restores them
with dtype, layer, parameter-count, entry-path confinement, and shape
validation; `models.read_portable_manifest` validates the manifest before any
file is read. Only trainable parameters reported by `layer.variables()` are
exported — non-trainable buffers such as BatchNorm running mean/variance are
not included; see [#743](https://github.com/vlang-science/vtl/issues/743). This is a
portable weight path, not a full ONNX or model-graph interchange.

**Next:** Grow interoperability, ONNX/model-graph interchange, pretrained model
availability, deployment and export paths, community examples, and migration
guidance.

## Verification rules

- Mark a capability complete only when its public API, tests, documentation,
  and a runnable example cover the promised behavior.
- Record semantic differences explicitly. Similar names do not imply identical
  defaults, broadcasting, dtype promotion, gradients, or error behavior.
- Treat CPU, CUDA, Vulkan, OpenCL, and MPI as separate validation targets. A
  feature implemented for one backend is not evidence that it works on all.
- Compare performance with reproducible workloads, equivalent precision,
  backend, thread count, warm-up, and memory limits. A single kernel benchmark
  does not establish framework-wide performance parity.
- Link each completed row or capability to the implementation, tests, and
  tutorial that support it. Keep unsupported PyTorch contracts clearly listed
  until they are implemented and validated.

## Primary references

- [PyTorch API reference](https://docs.pytorch.org/docs/stable/pytorch-api.html)
- [Tensor construction](https://docs.pytorch.org/docs/stable/generated/torch.tensor.html)
- [Autograd](https://docs.pytorch.org/docs/stable/autograd.html)
- [Neural-network modules](https://docs.pytorch.org/docs/stable/nn.html)
- [CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)
- [Optimizers](https://docs.pytorch.org/docs/stable/optim.html)
- [Data loading](https://docs.pytorch.org/docs/stable/data.html)
- [Serialization](https://docs.pytorch.org/docs/stable/notes/serialization.html)
- [Linear algebra](https://docs.pytorch.org/docs/stable/linalg.html)
- [FFT](https://docs.pytorch.org/docs/stable/fft.html)
