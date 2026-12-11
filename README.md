<div align="center">
  <p>
    <img
      width="188"
      height="188"
      src="static/vtl-logo.svg"
      alt="VTL tensor library logo"
    >
  </p>
  <h1>The V Tensor Library</h1>

[![Mentioned in Awesome V][awesomevbadge]][awesomevurl]
[![CI][workflowbadge]][workflowurl]
[![Documentation Portal][docsbadge]][docsurl]
[![Full ML][fullmlbadge]][fullmlurl]
[![Benchmarks][benchmarksbadge]][benchmarksurl]
[![License: MIT][licensebadge]][licenseurl]
![VSL Backed][vslbackedbadge]
![CUDA Optional][cudaoptionalbadge]
![Vulkan f32][vulkanbadge]

**VTL** is a pure-[V](https://vlang.io) tensor library for numerical computing
and machine learning — n-dimensional arrays, autograd, linear algebra via
[VSL](https://github.com/vlang-science/vsl), and a full neural network module.

Train small neural networks, experiment with autograd, and use VSL-backed CPU,
CUDA, and Vulkan compute paths from one V-native API.

[Vlang Science](https://github.com/vlang-science) |
[vlang.io](https://vlang.io) |
[Docs](https://vlang-science.github.io/vtl/) |
[API](https://vlang-science.github.io/vtl/api/) |
[Architecture](docs/ARCHITECTURE.md) |
[Tutorials](docs/TUTORIAL.md) |
[NumPy/ML migration](docs/TUTORIAL_NUMPY_ML_MIGRATION.md) |
[Histograms](docs/TUTORIAL_HISTOGRAMS.md) |
[PyTorch parity](docs/PYTORCH_PARITY.md) |
[Burn comparison](docs/BURN_PARITY.md) |
[ML Roadmap](docs/ML_ROADMAP.md) |
[Contributing](CONTRIBUTING.md) |
[VSL](https://github.com/vlang-science/vsl)

</div>

<a href="docs/README.md">
  <img
    src="static/vtl-feature-banner.svg"
    alt="VTL tensors, autograd, numerical computing, and CPU and GPU training paths"
    width="100%"
  >
</a>

<details>
  <summary>VTL and VSL architecture</summary>

  ![VTL tensor, VSL kernel, and compute backend architecture](docs/assets/vtl-architecture.png)

  [View SVG source](docs/assets/vtl-architecture.svg) · [PNG](docs/assets/vtl-architecture.png)
</details>

```v ignore
import vtl
t := vtl.from_array([1.0, 2, 3, 4], [2, 2])!
t.get([1, 1])
// 4.0
```

## Features

- **Tensors** — create, slice, indexed `take`/`take_nd`/`take_flat`/`put`, `choose`/`select`,
  `round_decimals`, `nan_to_num`, `compress`, `indices`, `pad`, set membership, reshape,
  transpose, move/roll axes,
  N-D diagonal views, NumPy-style Kronecker products, broadcast, map/reduce,
  `einsum`, and `complex128` storage with elementwise and matrix products
- **Autograd** — reverse-mode AD; arbitrary computational graphs
- **Neural networks** — `Sequential` API; Linear, Conv2D, LSTM, Attention, …
- **Losses & optimizers** — MSE, MAE, BCE, Hinge, Focal, CrossEntropy, Huber;
  Adam, AdamW, NAdam, RAdam, SGD, …
- **Linear algebra** — VSL-backed real matmul and general eigensolvers,
  pure-V complex128 matmul, solve, QR, LU, Cholesky, SVD, pinv
- **Hardware** — zero-copy `Tensor.data` for C libs; optional CUDA and Vulkan training paths

## ML Release Highlights

The ML beta scope is the high-level VTL API: tensors, autograd, layers, losses,
optimizers, datasets, and CPU training. CUDA and Vulkan paths are available for
opt-in validation and early adopters, but remain experimental backend
accelerators rather than stable user contracts.

| Area | Status |
|------|--------|
| f32 training | `Sequential` + MSE + Adam smoke tests |
| CUDA | Experimental opt-in Linear/Conv2D forward; f64 Linear/Conv2D/Dropout backward; activation chain and Adam slots |
| Vulkan | Experimental opt-in f32 Linear, Conv2D same-padding, ReLU/Sigmoid/Softplus/SELU/HardSwish, fused Adam shader |
| Datasets | MNIST, IMDB, CIFAR-10 loaders plus CI-safe synthetic examples |
| Benchmarks | VTL vs NumPy/PyTorch scripts and PR benchmark workflow |

For memory-safe local commands, see [DEV_LIGHTWEIGHT.md](docs/DEV_LIGHTWEIGHT.md).

## Quick start

```sh
v install --git https://github.com/vlang-science/vtl
```

A complete, runnable first program — autograd on `loss = sum(x²)` (save as
`quickstart.v`, run with `v run quickstart.v`):

```v
module main

import vtl
import vtl.autograd

fn main() {
	run() or { panic(err) }
}

fn run() ! {
	mut ctx := autograd.ctx[f64]()
	x := ctx.variable(vtl.from_1d([2.0, 3.0])!)
	mut loss := x.multiply(x)!.sum()!
	loss.backprop()!
	println('loss (2^2 + 3^2) = ${loss.value.to_array()}')
	println('gradient (2x) = ${x.grad.to_array()}')
}
```

Output (verified with V 0.5.3):

```text
loss (2^2 + 3^2) = [13.0]
gradient (2x) = [4.0, 6.0]
```

Building a small neural network on top of that context looks like:

```v ignore
import vtl
import vtl.autograd
import vtl.nn.layers
import vtl.nn.models
import vtl.nn.optimizers

mut ctx := autograd.ctx[f32]()
mut model := models.sequential_from_ctx[f32](ctx)
model.input([784])
model.linear(256)
model.linear(10)
model.mse_loss()

input_tensor := vtl.zeros[f32]([64, 784])
mut x := ctx.variable(input_tensor)
y_pred := model.forward(x)!

target := vtl.zeros[f32]([64, 10])
mut loss_val := model.loss(y_pred, target)!
loss_val.backprop()!

mut opt := optimizers.adam_optimizer[f32](optimizers.AdamOptimizerConfig{
	learning_rate: 0.001
})
opt.build_params(model.info.layers)
opt.update()!
```

## Module overview

| Module | Purpose | Guide |
|--------|---------|-------|
| `vtl` | Tensor creation, slicing, broadcasting, reductions | [First steps](docs/TUTORIAL_FIRST_STEPS.md) |
| `vtl.array_api` | Explicit, capability-discoverable Python Array API subset | [Array API namespace](array_api/README.md) |
| Complex tensors | `math.complex.Complex` storage and elementwise arithmetic | [Complex tensors](docs/TUTORIAL_COMPLEX.md) |
| `vtl.fft` | Real and complex FFTs via VSL PocketFFT | [FFT](docs/TUTORIAL_FFT.md) |
| `vtl.csv` | Numeric CSV tensor input and output | [NumPy I/O](docs/TUTORIAL_NUMPY_IO.md) |
| `vtl.npy` / `vtl.npz` | Typed NumPy array and archive I/O | [NumPy I/O](docs/TUTORIAL_NUMPY_IO.md) |
| `vtl.autograd` | Differentiable operations and backpropagation | [Autograd](docs/TUTORIAL_AUTOGRAD.md) |
| `vtl.autograd_cuda` | Optional CUDA autograd | [Device memory](docs/DEVICE_MEMORY.md) |
| `vtl.la` | VSL-backed linear algebra | [Linear algebra](docs/TUTORIAL_LINEAR_ALGEBRA.md) |
| `vtl.nn` | Layers, losses, optimizers, and training | [Neural networks](docs/TUTORIAL_NEURAL_NETWORKS.md) |
| `vtl.nn.models` | Model construction, training, serialization | [Neural networks](docs/TUTORIAL_NEURAL_NETWORKS.md) |
| `vtl.nn.layers` | Dense, convolutional, recurrent, and attention layers | [Neural networks](docs/TUTORIAL_NEURAL_NETWORKS.md) |
| `vtl.nn.loss` | Regression and classification losses | [Neural networks](docs/TUTORIAL_NEURAL_NETWORKS.md) |
| `vtl.nn.optimizers` | Optimizers and learning-rate schedulers | [Optimizers](docs/TUTORIAL_OPTIMIZERS.md) |
| `vtl.nn.data` | Neural-network data loaders | [Examples](examples/README.md) |
| `vtl.nn.internal` | Internal tensor and activation operations | [Source](nn/internal/) |
| `vtl.nn.gates` | Neural-network autograd gates | [Autograd](docs/TUTORIAL_AUTOGRAD.md) |
| `vtl.datasets` | MNIST, CIFAR-10, and IMDB loaders | [Datasets](datasets/README.md) |
| `vtl.stats` | Averages, descriptive statistics, and summaries | [Reductions](docs/TUTORIAL_REDUCTIONS.md) |
| Core lookup | Unique values, indexing, and set operations | [Indexing](docs/TUTORIAL_INDEXING.md) |
| `vtl.ml.metrics` | Machine-learning metrics and evaluation | [Source](ml/metrics/) |
| `vtl.storage` | CPU, CUDA, VCL, and Vulkan storage | [Device memory](docs/DEVICE_MEMORY.md) |

## Device naming

Device families and ordinals live in the root `vtl` module, beside tensors and
dtypes: `vtl.parse_device('cuda:0')!` returns a `DeviceRef` with private,
validated fields and accessors (`family()`, `ordinal()`,
`has_explicit_ordinal()`, `name()`). `compiled()` reports whether the build
includes that backend using the same flags as tensor transfer paths (`-d cuda`,
`-d vulkan`, `-d vcl` for OpenCL/VCL). `ensure_available()` also checks the
runtime device count, so an out-of-range ordinal such as `cuda:99` is rejected.

```v ignore
import vtl

device := vtl.parse_device('cuda:0')!
device.ensure_available()!
println(device.name())
```

## Installation

VTL uses [VSL](https://github.com/vlang-science/vsl) for linear algebra. The core `vtl`
module works without optional system BLAS/LAPACK, but LA features need VSL.

Follow [VSL install instructions](https://github.com/vlang-science/vsl#install-vsl-locally),
then:

```sh
v install vtl
```

## Testing

```sh
# Run the full scoped suite from ~/.vmodules; compiler parallelism is disabled
# to keep the local memory ceiling predictable.
cd ~/.vmodules
systemd-run --user --scope --property=MemoryMax=4G --property=MemorySwapMax=0 \
	env VJOBS=2 VTL_NO_PARALLEL=1 ./vtl/bin/test
```

See [DEV_LIGHTWEIGHT.md](docs/DEV_LIGHTWEIGHT.md) for memory-safe subsets in CI.
See [PAIRED_RELEASES.md](docs/PAIRED_RELEASES.md) for VTL/VSL candidate release validation.

## Documentation

### Start Here

| Goal | Read |
|------|------|
| Learn tensors | [First steps](docs/TUTORIAL_FIRST_STEPS.md) |
| Understand architecture | [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · [Org Roadmap](https://github.com/orgs/vlang-science/projects/1) |
| Browse API reference | [VTL Portal](https://vlang-science.github.io/vtl/) · [VTL API Reference](https://vlang-science.github.io/vtl/api/) |
| Learn autograd | [Autograd tutorial](docs/TUTORIAL_AUTOGRAD.md) |
| Build neural networks | [Neural networks](docs/TUTORIAL_NEURAL_NETWORKS.md) |
| Pick optimizers | [Optimizers](docs/TUTORIAL_OPTIMIZERS.md) |
| Run examples | [Examples catalog](examples/README.md) |
| Use datasets | [Datasets](datasets/README.md) |
| Exchange NumPy `.npy` arrays | [`.npy` input/output](docs/TUTORIAL_NUMPY_IO.md) |
| Quantize tensors for INT8 inference | [Quantization API](quantization/README.md), [example](examples/quantization_int8/main.v) |
| Load numeric CSV data | [CSV and NumPy I/O](docs/TUTORIAL_NUMPY_IO.md) |
| Use GPU paths safely | [DEV_LIGHTWEIGHT.md](docs/DEV_LIGHTWEIGHT.md), [DEVICE_MEMORY.md](docs/DEVICE_MEMORY.md) |

| Tutorial | Topic |
|----------|-------|
| [TUTORIAL_FIRST_STEPS.md](docs/TUTORIAL_FIRST_STEPS.md) | Tensor creation, indexing, slicing |
| [TUTORIAL_MATH_UFUNCS.md](docs/TUTORIAL_MATH_UFUNCS.md) | NumPy-style elementwise math and binary decomposition |
| [TUTORIAL_MAP_REDUCE.md](docs/TUTORIAL_MAP_REDUCE.md) | `map` / `nmap` and reductions |
| [TUTORIAL_AUTOGRAD.md](docs/TUTORIAL_AUTOGRAD.md) | `Variable`, gates, backprop |
| [TUTORIAL_REDUCTIONS.md](docs/TUTORIAL_REDUCTIONS.md) | argmax / argmin / cumsum |
| [TUTORIAL_NEURAL_NETWORKS.md](docs/TUTORIAL_NEURAL_NETWORKS.md) | Layers, losses, `Sequential` |
| [TUTORIAL_OPTIMIZERS.md](docs/TUTORIAL_OPTIMIZERS.md) | Adam, AdamW, RMSProp, schedulers |
| [TUTORIAL_LINEAR_ALGEBRA.md](docs/TUTORIAL_LINEAR_ALGEBRA.md) | LA basics via VSL |
| [TUTORIAL_FFT.md](docs/TUTORIAL_FFT.md) | One-dimensional real Fourier transforms via PocketFFT |
| [TUTORIAL_ADVANCED_LA.md](docs/TUTORIAL_ADVANCED_LA.md) | QR, LU, Cholesky, pinv |
| [TUTORIAL_BROADCASTING.md](docs/TUTORIAL_BROADCASTING.md) | Broadcasting rules |
| [TUTORIAL_SLICING.md](docs/TUTORIAL_SLICING.md) | Slicing and views |

Full index: [`docs/README.md`](docs/README.md).

## Built with VTL

- [**`vlang-science/llama.v`**](https://github.com/vlang-science/llama.v) (MIT, created and led by
  [@james-yusuke](https://github.com/james-yusuke)) — Native V LLM & multimodal GGUF inference
  engine (Llama, Qwen2/3/3.5/3-VL/3-ASR, Gemma 1–4, EmbeddingGemma 2, Phi-3, BitNet, LFM2) on CPU
  (`vtl`, `vsl.blas`), Vulkan (`vtl`, `vsl.vulkan`), CUDA, Metal, and OpenCL.

## Contributors

VTL's early development was inspired by `vnum`, part of the Vlang Num group,
and the work of [Christopher Zimmerman](https://github.com/christopherzimmerman).
The core was reimplemented while keeping that lineage and inspiration. The
original `vnum` work carried a BSD 3-Clause license with attribution to
`vlang-num contributors`; the historical license text is preserved in the
[VTL repository history](https://github.com/vlang-science/vtl/blob/32a9a609/LICENSE).
This acknowledgment records that history and does not change VTL's current
license, shown below.

<a href="https://github.com/vlang-science/vtl/contributors">
  <img src="https://contrib.rocks/image?repo=vlang-science/vtl" alt="VTL contributors"/>
</a>

Made with [contributors-img](https://contrib.rocks).

## License

[MIT](LICENSE)

[awesomevbadge]: https://awesome.re/mentioned-badge.svg
[workflowbadge]: https://github.com/vlang-science/vtl/actions/workflows/ci.yml/badge.svg
[docsbadge]: https://github.com/vlang-science/vlang-science.github.io/actions/workflows/deploy.yml/badge.svg
[fullmlbadge]: https://github.com/vlang-science/vtl/actions/workflows/ci-full-ml.yml/badge.svg
[benchmarksbadge]: https://github.com/vlang-science/vtl/actions/workflows/benchmark-pr-comment.yml/badge.svg
[licensebadge]: https://img.shields.io/badge/License-MIT-blue.svg
[vslbackedbadge]: https://img.shields.io/badge/VSL-backed-027d9c?logo=v
[cudaoptionalbadge]: https://img.shields.io/badge/CUDA-optional-76b900?logo=nvidia
[vulkanbadge]: https://img.shields.io/badge/Vulkan-f32-ac162c?logo=vulkan
[awesomevurl]: https://github.com/vlang/awesome-v/blob/master/README.md#scientific-computing
[workflowurl]: https://github.com/vlang-science/vtl/actions/workflows/ci.yml
[docsurl]: https://vlang-science.github.io/vtl/
[fullmlurl]: https://github.com/vlang-science/vtl/actions/workflows/ci-full-ml.yml
[benchmarksurl]: https://github.com/vlang-science/vtl/actions/workflows/benchmark-pr-comment.yml
[licenseurl]: https://github.com/vlang-science/vtl/blob/main/LICENSE
