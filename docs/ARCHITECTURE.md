# VTL Architecture Guide

This document describes the internal architecture, module boundaries, memory contracts,
conditional compilation rules, and verification model of `vlang-science/vtl`. For operational
rules and commands, see [`../AGENTS.md`](../AGENTS.md).

---

## 1. System Overview & VSL Foundation

```text
+-------------------------------------------------------------------+
|                        vlang-science/vtl (Tensor & ML)                    |
|  nn/ (layers, models, loss, optimizers, hooks, gates, types)      |
|  autograd/  |  amp/  |  quantization/  |  sparse/  |  datasets/   |
|  la/  |  fft/  |  stats/  |  ml/metrics/  |  npy/ npz/ csv/       |
|  vtl.Tensor[T] (views, strides, broadcast, ufuncs, reductions)    |
|  vtl.storage (CpuStorage, conditional CUDA / Vulkan / VCL)        |
+---------------------------------+---------------------------------+
                                  | v.mod lockstep: vsl@v<version>
                                  v
+-------------------------------------------------------------------+
|                   vlang-science/vsl (Numerical & GPU Core)                |
|  blas/ (pure-V, CBLAS, AVX2) | lapack/ | la/ | fun/ | fft/        |
|  compute/ (backend dispatch) | cuda/   | vulkan/    | vcl/        |
+-------------------------------------------------------------------+
```

![VTL tensor, VSL kernel, and compute backend architecture](assets/vtl-architecture.png)

Source diagram: [`assets/vtl-architecture.svg`](assets/vtl-architecture.svg).

### Lockstep Dependency Contract
- `vtl/v.mod` pins `dependencies: ['vsl@v<version>']` to match `vtl`'s own release version
  (`0.2.0-beta.3` on `main`).
- [`PAIRED_RELEASES.md`](PAIRED_RELEASES.md) and
  [`../tools/check_paired_release.py`](../tools/check_paired_release.py) enforce exact parity
  across the VTL release tag, `vtl/v.mod`, the `vsl@v<version>` dependency, and `vsl/v.mod`.
- **Stability Contract:** [`ML_BETA_API_REVIEW.md`](ML_BETA_API_REVIEW.md) partitions the
  repository into three tiers:
  1. **Beta-stable user surface:** `vtl`, `vtl.autograd`, `vtl.nn.models`, `vtl.nn.layers`,
     `vtl.nn.loss`, `vtl.nn.optimizers` (CPU), `vtl.datasets`, `vtl.storage`.
  2. **Experimental surface:** `autograd_cuda`, `*_cuda*`, `*_vulkan*`, `try_*` / `*_hooks_*` /
     `*_bind_*`, low-level `storage/{cuda,vcl,vulkan}_*`.
  3. **Internal support:** `nn/internal/**` and `nn/gates/**` adapters.

---

## 2. Tensor Core, Storage & Layout Model

### 2.1 `Tensor[T]` and `MemoryFormat`
Defined in [`../a_tensor.v`](../a_tensor.v):

```v ignore
pub enum MemoryFormat {
	row_major
	col_major
}

@[heap]
pub struct Tensor[T] {
pub mut:
	data    &storage.CpuStorage[T] = unsafe { nil }
	memory  MemoryFormat
	size    int
	shape   []int
	strides []int
}
```

- **Default Layout:** Tensors default to `MemoryFormat.row_major` with explicit `shape` and
  element `strides`.
- **Views vs Copies:** Stride-compatible operations (`view`, `slice`, `transpose`, and eligible
  `reshape` calls) share the underlying `CpuStorage[T]` buffer. Operations that cannot preserve
  strided aliasing—or explicit calls to `copy` and `contiguous`—allocate independent owned
  storage (see [`OPERATOR_SEMANTICS.md`](OPERATOR_SEMANTICS.md) and
  [`../storage/README.md`](../storage/README.md)).
- **Homogeneous Core Boundary:** Per [ADR-0001](adr/0001-structured-array-boundary.md),
  `Tensor[T]` stores one homogeneous element type `T` per tensor; heterogeneous/record tables
  belong in an external companion package, not inside `Tensor[T]` or `npy/`.
- **Optional External Format Boundary:** Optional formats such as HDF5 (`#779`) stay isolated
  behind explicit boundary policies rather than adding hollow stubs or hard dependencies to core
  `vtl`.

### 2.2 VTL Row-Major ↔ VSL Column-Major Boundary
- `vtl.la` translates `Tensor[T]` shapes and layouts to `vsl.la`, `vsl.blas`, and `vsl.lapack`.
- Public `vsl.la.Matrix[T]` and `vsl.compute` APIs operate in row-major order while
  `vsl.blas.cm_*`, `vsl.blas.blas64`, cuBLAS, Vulkan, and VCL kernels expect column-major
  layouts internally.
- `vtl.la` supports both real VSL-backed BLAS/LAPACK paths (`-d vsl_lapack_lapacke` for LAPACKE
  SVD) and pure-V fallbacks (including `complex128` matrix multiplication and pure-V Jacobi
  SVD).

---

## 3. Autograd & NN Opaque Dispatch Architecture

### 3.1 Graph Engine (`autograd/`)
`vtl.autograd` implements reverse-mode automatic differentiation using `Context[T]`,
`Variable[T]`, `Payload[T]`, and `Gate[T]`:

- `Variable[T]` tracks values, gradients, `requires_grad`, and parent edges inside a `Context[T]`.
- `backprop()` seeds the output gradient with ones and traverses the recorded graph once in
  reverse topological order, consuming the graph.
- `autograd.grad_check` verifies analytical backward rules against central finite differences.

### 3.2 Why `BackwardFn` and `nn.types.Layer[T]` Use `voidptr`
At graph and model storage boundaries, typed generic interfaces are intentionally erased to
`voidptr`:

- [`../autograd/gate.v`](../autograd/gate.v):
  `pub type BackwardFn = fn (gate voidptr, payload voidptr) ![]voidptr`
- [`../nn/types/layer.v`](../nn/types/layer.v):
  `Layer[T]` stores `ptr voidptr` alongside `LayerForwardFn`, `LayerForwardModeFn`,
  `LayerOutputShapeFn`, and `LayerVariablesFn` taking/returning `voidptr`.

**Architectural Rationale:** Storing generic interfaces (`Gate[T]`) or generic closures directly
inside heterogeneous containers (`Node[T]`, `Sequential[T]`) triggers V compiler
generic-interface specialization drift when `f32` and `f64` instantiations coexist in the same
program. Concrete layers (`nn/layers/`), gates (`nn/gates/`), and losses (`nn/loss/`) stay
strongly typed internally and convert only at the wrapper edge via `tensor_ptrs_to_voidptrs` and
`variable_ptrs_to_voidptrs`.

### 3.3 Module Hooks & Internal Kernels
- [`../nn/hooks/`](../nn/hooks/) wraps `types.Layer[T]` via delegation (`docs/MODULE_HOOKS.md`)
  to register forward pre-hooks, forward hooks, and backward hooks without changing layer
  structs or `Sequential[T]` serialization.
- [`../nn/internal/`](../nn/internal/) houses shared low-level tensor/activation/cuDNN helpers
  used across `nn/layers/` and `nn/gates/`. Treat `nn/internal` as internal implementation
  detail, not public user API.

---

## 4. Device Memory & GPU Execution Policy

See [`DEVICE_MEMORY.md`](DEVICE_MEMORY.md) and [`VSL_VTL_CUDA.md`](VSL_VTL_CUDA.md) for full
details.

### 4.1 Host-Canonical Policy & Opt-In Environment Flags
CPU `CpuStorage[T]` remains the canonical owner of model parameters, serialization state, and
`Variable[T]` tensors. GPU execution is **strictly opt-in** at both compile time (`-d cuda`, `-d
vulkan`, `-d vcl`) and runtime:

| Stage / Path | Host vs Device Residency | Opt-In Flags |
|---|---|---|
| Parameters & Checkpoints | Always canonical on CPU (`CpuStorage[T]`) | Default |
| CUDA Forward (`Linear`, `Conv2D`) | `DeviceSession` reuses GPU buffers; syncs result to host | `-d cuda` + `VTL_USE_CUDA=1` |
| CUDA Activation Chain | Chains activations across eligible `Linear` layers on GPU | `-d cuda` + `VTL_GPU_ACTIVATIONS=1` |
| CUDA Backward | cuBLAS `Linear`/`Dropout` (`f64`), cuDNN `Conv2D`/`BatchNorm2D`/`MaxPool2D` | `-d cuda` + `VTL_CUDA_BACKWARD=1` |
| CUDA Optimizer (Adam) | Persistent `m`/`v`/parameter slots in `DeviceSession` | `-d cuda` + `VTL_CUDA_OPTIMIZER=1` |
| Vulkan `f32` Stack | `Linear`, same-padding `Conv2D`, ReLU/Sigmoid/Softplus/SELU/HardSwish, fused `adam_step` | `-d vulkan` + `VTL_USE_VULKAN=1` (`v -prod`) |
| Vulkan Resident Inference | `Sequential[f32].forward_vulkan_inference` keeps adjacent ReLU/Sigmoid on GPU | `-d vulkan` + `VTL_USE_VULKAN=1` |
| OpenCL / VCL (`storage/vcl_d_vcl.v`) | Tensor round-trip & `add_scalar` smoke; full GEMM/NN dispatch open in `#750` | `-d vcl` |

### 4.2 Non-Generic CUDA C-Call Boundary & cuDNN Format Caveat
- `nn/internal/cudnn_norm_pool_d_cuda.v` allocates and copies device buffers via direct C
  runtime calls (`C.cudaMalloc`, `C.cudaMemcpy`, `C.cudaFree`) instead of instantiating VSL's
  generic `gpu.CudaMemory[T]` across module boundaries, avoiding V CUDA test codegen failures.
- `vsl`'s `cuda.cudnn_tensor_nchw` constant evaluates to `1` (`CUDNN_TENSOR_NHWC` in cuDNN
  9.27). Therefore `nn/internal/cudnn_norm_pool_d_cuda.v` defines `cudnn_tensor_format_nchw = 0`
  explicitly for NCHW descriptors.

---

## 5. Conditional Compilation (`_d_*` / `_notd_*`) & Module Placement

### 5.1 Conditional Build Matrix
Every conditional symbol called from non-conditional code MUST have paired `_d_<flag>.v` and
`_notd_<flag>.v` implementations with matching public/module-internal signatures:

| Compile Flag | Conditional Files (`_d_<flag>.v` / `_notd_<flag>.v`) | Subsystems Covered |
|---|---|---|
| `-d cuda` | `tensor_cuda_*`, `storage/cuda_*`, `autograd/variable_f64_gpu_d_cuda.v`, `autograd_cuda/*`, `nn/layers/linear_*_cuda*`, `nn/gates/layers/{linear,dropout}_*cuda*`, `nn/internal/{attention,batchnorm_spatial,conv2d,conv2d_backward,cudnn_norm_pool,embedding,layer_norm_cudnn,lstm,maxpool2d_backward}_*cuda*`, `nn/optimizers/adam_*cuda*`, `quantization/{conv2d,linear}_cuda_*` | CUDA storage, `DeviceSession`, NN forward/backward, Adam slots, INT8 inference |
| `-d vulkan` | `tensor_vulkan_*`, `storage/vulkan_*`, `nn/layers/{activation,linear}_*vulkan*`, `nn/gates/layers/linear_gate_*vulkan*`, `nn/internal/{conv2d,conv2d_backward,linear_vulkan_backward}_*vulkan*`, `nn/models/sequential_vulkan_*`, `nn/optimizers/adam_f32_vulkan_*` | Vulkan `f32` storage, layers, gates, resident inference, fused Adam |
| `-d vcl` | `tensor_vcl_*`, `tensor_any_*vcl*`, `broadcast_d_vcl.v`, `util_d_vcl.v`, `storage/vcl_d_vcl.v` | OpenCL/VCL tensor transport & smoke path |
| `-d vsl_lapack_lapacke` | `la/svd_backend_d_vsl_lapack_lapacke.v` ↔ `la/svd_backend_notd_vsl_lapack_lapacke.v` | Native LAPACKE SVD backend vs pure-V Jacobi fallback |

### 5.2 Module Placement Rules
New features must fit into existing canonical directories (`vtl` root, `storage/`, `la/`,
`autograd/`, `nn/*`, `npy/`, `npz/`, `datasets/`, `sparse/`, `quantization/`, `amp/`,
`profiler/`, `benchmarks/`). Do not create new top-level directories or submodules without prior
issue discussion and maintainer approval in [`ROADMAP.md`](../ROADMAP.md).

---

## 6. Testing, Memory Safety & Benchmark Architecture

### 6.1 Scoped Test Execution (`bin/test`)
Because compiling the full VTL module graph simultaneously can consume 10–20+ GB of RAM,
[`../bin/test`](../bin/test) discovers all directories containing `*_test.v` and runs each
package separately—and runs heavy packages (`autograd_tests`, `autograd_tests/gate_iso`, `la`,
`datasets`, `fft`, `nn`, `nn/models`, `nn/internal`, `nn/layers`, `nn/loss`, `nn/optimizers`,
`stats`, `tests/core`) **one test file at a time**. Local runs cap memory with `systemd-run`
(`MemoryMax=2G`/`4G`, `MemorySwapMax=0`, `VJOBS=1`, `VTL_NO_PARALLEL=1`). See
[`DEV_LIGHTWEIGHT.md`](DEV_LIGHTWEIGHT.md).

### 6.2 Public Docs & Test Reliability Gates
- **Public Documentation Zero Debt:**
  [`../tools/audit_public_docs.py`](../tools/audit_public_docs.py) verifies that every `pub
  fn|struct|interface|enum|type|const` (outside examples, benchmarks, tests, SPIR-V blobs, and C
  bindings) has an immediate `//` doc comment (`missing_public_docs=0`, enforced in CI).
- **Independent Error Tests:** Never chain multiple `or { return }` assertions in a single `fn
  test_*` function, as early returns skip later assertions silently.

### 6.3 Benchmark Architecture
Matched VTL vs NumPy/PyTorch benchmarks live in
[`../benchmarks/vs_numpy/`](../benchmarks/vs_numpy/) and [`../benchmarks/`](../benchmarks/).
Benchmarks compile with `-prod` (`-cflags -fno-lto`) and run as separate executables outside
compilation timing. On PRs modifying kernels or benchmarks,
`.github/workflows/benchmark-pr-comment.yml` runs the suite and enforces a **3× CPU matmul
slowdown budget** vs NumPy (unless labeled `performance-exempt`).
