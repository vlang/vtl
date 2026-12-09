# AGENTS.md — Maintainer & AI Agent Guide for `vlang-science/vtl`

This file is the canonical operational contract for human maintainers and AI coding agents
working on `vlang-science/vtl`. Read it alongside [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md),
[`ROADMAP.md`](ROADMAP.md), and [`CONTRIBUTING.md`](CONTRIBUTING.md) before modifying code.

---

## 1. Purpose & Ecosystem Boundary (`vsl` vs `vtl`)

`vtl` (`v.mod`: `name: 'vtl'`, `version: '0.2.0-beta.3'`) is the pure-V tensor, autograd,
neural-network, linear-algebra wrapper, quantization, sparse, and dataset library built on
[`vlang-science/vsl`](https://github.com/vlang-science/vsl) (`dependencies: ['vsl@v0.2.0-beta.3']`).

- **`vsl` (Foundation Layer, `dependencies: []`)** owns BLAS/LAPACK (`blas/`, `lapack/`),
  scalar/matrix linear algebra (`la/`), special functions (`fun/`), ODEs, quadrature, roots,
  interpolation (`poly/`), statistics/distributions (`stats/`, `dist/`), classical ML (`ml/`),
  plotting (`plot/`), and backend compute primitives (`compute/`, `cuda/`, `vulkan/`, `vcl/`).
- **`vtl` (Tensor & ML Layer)** owns N-dimensional `Tensor[T]`,
  views/strides/broadcasting/ufuncs, `autograd/`, `nn/`, `la/` tensor wrappers, `fft/`, `amp/`,
  `quantization/`, `sparse/`, `datasets/`, `storage/`, `npy/`/`npz/`/`csv/`, `array_api/`, and
  `profiler/`.
- **Lockstep Releases:** `vtl` and `vsl` publish paired `v<version>` tags
  (`docs/PAIRED_RELEASES.md`). `tools/check_paired_release.py` enforces exact equality across
  the VTL tag, `vtl/v.mod` version, `vtl/v.mod` `vsl@v<version>` dependency, and `vsl/v.mod`
  version.
- **API Stability Tiers:** See [`docs/ML_BETA_API_REVIEW.md`](docs/ML_BETA_API_REVIEW.md) for
  the beta-stable surface (`vtl`, `autograd`, `nn.models`, `nn.layers`, `nn.loss`,
  `nn.optimizers`, `datasets`, `storage`) vs experimental GPU hooks (`autograd_cuda`, `*_cuda*`,
  `*_vulkan*`) and internal support (`nn/internal/`).

---

## 2. Repository & Module Map

| Module / Path | Responsibility | Stability / Notes |
|---|---|---|
| Root `vtl` (`*.v`) | `Tensor[T]`, `MemoryFormat`, creation (`creation.v`), slicing, indexing, broadcasting, ufuncs, reductions, masked arrays, einsum, `complex128`, device/backend hooks | Beta-stable core API |
| `autograd/` | Reverse-mode AD (`Context[T]`, `Variable[T]`, `Payload[T]`, `Gate[T]`, `BackwardFn`, `grad_check`) | Beta-stable; `BackwardFn` uses `voidptr` |
| `autograd_cuda/` | Opt-in CUDA `DeviceSession`, activation chaining, backward & optimizer slots | Experimental (`-d cuda`) |
| `autograd_tests/` | Isolated autograd & `gate_iso/` tests | Run one file at a time |
| `nn/layers/` | Linear, Conv1D, Conv2D, activations, pooling, BatchNorm, LayerNorm, Embedding, LSTM, GRU, Attention | Beta-stable factories (`*_layer`) |
| `nn/models/` | `Sequential[T]`, training/eval mode, serialization & checkpoints | Beta-stable (`f32` primary training path) |
| `nn/loss/` | MSE, MAE, BCE, CrossEntropy, Huber, Hinge, Focal, KL, NLL | Beta-stable |
| `nn/optimizers/` | Adam, AdamW, SGD, RMSProp, AdaGrad, NAdam, RAdam, LR schedulers | Beta-stable CPU; experimental GPU hooks |
| `nn/gates/` | Autograd gates for `activation/`, `layers/`, and `loss/` | Internal/extension boundary |
| `nn/types/` | Type-erased `Layer[T]`, `Loss[T]`, `Module[T]` wrappers using `voidptr` | Opaque dispatch boundary |
| `nn/hooks/`, `nn/data/`, `nn/internal/` | Module forward/backward hooks, NN data adapters, low-level internal kernels | `nn/internal/` is internal-only |
| `la/` | Tensor linear algebra (`matmul`, `tensordot`, `solve`, `lstsq`, `qr`, `lu`, `cholesky`, `pinv`, `svd`, `eigh`, `eig`, norms) | Wraps `vsl`; `-d vsl_lapack_lapacke` for SVD |
| `fft/`, `stats/`, `ml/metrics/` | VSL PocketFFT wrappers, descriptive stats, ML evaluation metrics | Core numerical utilities |
| `amp/`, `quantization/`, `sparse/` | `GradScaler`, INT8 quantization + CUDA INT8 hooks, COO sparse tensors | Specialized ML subsystems |
| `datasets/`, `npy/`, `npz/`, `csv/` | MNIST, CIFAR-10, IMDB, `DataLoader`, NumPy array/archive I/O, CSV I/O | `npy`/`npz` enforce numeric dtypes |
| `storage/` | `CpuStorage[T]` and conditional CUDA/Vulkan/VCL backing storage | Low-level storage abstractions |
| `array_api/`, `profiler/` | Explicit Python Array API subset; opt-in CPU timing and memory profiler | Discoverable opt-in APIs |
| `tests/`, `benchmarks/`, `tools/`, `bin/` | Core/subsystem tests, `vs_numpy` benchmarks, `audit_public_docs.py`, `check_paired_release.py`, `bin/test` | Scoped test runner prevents OOM |

### Root `vtl` Source Organization
- **Core struct & layouts:** `a_tensor.v` (`Tensor[T]`, `MemoryFormat`), `creation.v`,
  `mat_creation.v`, `cast.v`, `dtype.v`, `constraints.v`, `build.v`
- **Indexing & views:** `indexing.v`, `indices.v`, `manipulation.v`, `split.v`, `stack.v`,
  `diagonal.v`, `triangular.v`, `pad.v`, `selection.v`, `lookup.v`, `set.v`, `sort.v`,
  `search.v`, `unique_axis.v`
- **Elementwise, math & reductions:** `broadcast.v`, `ufunc.v`, `math.v`, `math_op.v`,
  `math_decomposed.v`, `math_log_domain.v`, `math_promoted.v`, `math_promoted_scalar_extrema.v`,
  `fun*.v`, `bitwise.v`, `reduction.v`, `einsum.v`, `kron.v`, `diff.v`, `polynomial.v`,
  `complex.v`
- **Masked arrays, RNG & iterators:** `mask.v`, `masked_array.v`, `masked_weighted_average.v`,
  `quantile_method.v`, `rand.v`, `iter.v`, `iter_axis.v`, `multi_index.v`
- **Backend dispatch pairs:** `tensor_cuda_*.v`, `tensor_vulkan_*.v`, `tensor_vcl_*.v`,
  `tensor_any*.v`, `broadcast_d_vcl.v`, `util_d_vcl.v`

---

## 3. Strict Module Placement & Anti-Sprawl Policy

**NEVER create a new top-level directory or submodule** unless explicitly proposed and approved
in a GitHub issue first. Danger.js automatically warns whenever a PR creates a new top-level
directory or `*/v.mod` manifest.

| Functionality | Canonical Location | Do NOT Create |
|---|---|---|
| Tensor creation, shape/dtype/device options, core ops, array interop views | Root `vtl` (`creation.v`, etc.) | `vtl.creation`, `vtl.devices`, `vtl.interop` |
| Memory storage & accelerator buffers | `storage/` (+ thin root helper if public) | Top-level buffer package |
| Non-numeric `.npy`/`.npz` dtype & archive support | `npy/` / `npz/` | `vtl.dtypes` |
| Heterogeneous structured/record tables | External companion package ([ADR-0001](docs/adr/0001-structured-array-boundary.md)) | Record fields inside `Tensor[T]` or `npy` |
| Optional HDF5 interoperability | Explicit boundary policy (`#779`) | Hollow stub modules without real I/O |
| Neural network layers, models, losses, optimizers, gates | `nn/{layers,models,loss,optimizers,gates}/` | Standalone top-level ML submodules |
| Low-level CUDA/cuDNN/Vulkan helper kernels | `nn/internal/` or `autograd_cuda/` | Public end-user backend submodules |

---

## 4. Hard Architectural, Language & Compiler Rules

### 4.1 `voidptr` Generic-Interface Rule (Critical)
Graph and model dispatch (`autograd.BackwardFn` in `autograd/gate.v` and `nn.types.Layer[T]`
callbacks in `nn/types/layer.v`) MUST keep parameters and return values as opaque `voidptr` at
storage/dispatch boundaries. Storing generic interfaces directly in `Node[T]` or `Sequential[T]`
causes V compiler generic specialization drift between `Payload[f32]` and `Payload[f64]`:

```v ignore
// Required boundary signature pattern (autograd/gate.v, nn/types/layer.v)
pub type BackwardFn = fn (gate voidptr, payload voidptr) ![]voidptr
pub type LayerForwardFn = fn (layer voidptr, input voidptr) !voidptr
```

### 4.2 Non-Generic CUDA C-Call Boundary & `cudnn_tensor_nchw` Caveat
Low-level CUDA/cuDNN helpers (`nn/internal/cudnn_norm_pool_d_cuda.v`) must call C runtime
symbols directly (`C.cudaMalloc`, `C.cudaMemcpy`, `C.cudaFree`) instead of instantiating VSL's
generic `gpu.CudaMemory[T]` across module boundaries, which breaks codegen in VTL CUDA tests.
Also note `vsl`'s `cuda.cudnn_tensor_nchw` equals `1` (`CUDNN_TENSOR_NHWC` in cuDNN 9.27), so
VTL defines `cudnn_tensor_format_nchw = 0` (`docs/VSL_VTL_CUDA.md`).

### 4.3 Row-Major vs VSL Column-Major Boundary
`Tensor[T]` defaults to `MemoryFormat.row_major` with explicit `shape` and `strides`. Views
(`view`, `slice`, `transpose`, and eligible `reshape`) share storage; `copy` and `contiguous`
allocate independent buffers (`docs/OPERATOR_SEMANTICS.md`). `vtl.la` bridges VTL tensors to
`vsl.la`, `vsl.blas`, and `vsl.cuda`.

### 4.4 Conditional Compilation (`_d_*` / `_notd_*`) & Runtime Opt-In Flags
Every `_d_<flag>.v` file (`cuda`, `vulkan`, `vcl`, `vsl_lapack_lapacke`) providing symbols
referenced by default builds MUST have a paired `_notd_<flag>.v` stub with identical signatures
so CPU builds compile cleanly without `-d <flag>` (for example, `storage/cuda_d_cuda.v` ↔
`storage/cuda_notd_cuda.v` and `la/svd_backend_d_vsl_lapack_lapacke.v` ↔
`la/svd_backend_notd_vsl_lapack_lapacke.v`). GPU execution stays strictly opt-in
(`docs/DEVICE_MEMORY.md`):

| Variable | Effect | Required Build Flag |
|---|---|---|
| `VTL_USE_CUDA=1` | Enable CUDA forward for eligible ops (`Linear`, `Conv2D`) | `-d cuda` |
| `VTL_GPU_ACTIVATIONS=1` | Chain GPU activations across `Linear` layers | `-d cuda` |
| `VTL_CUDA_BACKWARD=1` | cuBLAS/cuDNN backward paths (Linear, Conv2D, BatchNorm2D, MaxPool2D, f64 Dropout) | `-d cuda` |
| `VTL_CUDA_OPTIMIZER=1` | Persistent cuBLAS Adam moment slots in `DeviceSession` | `-d cuda` |
| `VTL_USE_VULKAN=1` | f32 Linear/Conv2D/activations/Adam via Vulkan (`v -prod` recommended) | `-d vulkan` |
| `VTL_TEST_CUDA=1` / `VTL_TEST_VULKAN=1` | Opt-in GPU integration tests | `-d cuda` / `-d vulkan` |
| `VTL_NO_PARALLEL=1` | Pass `-no-parallel` in `./bin/test` to cap local compiler RAM | none |

### 4.5 Error Handling & No Dead Test Assertions (`or { return }` Trap)
Return V errors (`!`) on invalid shapes, dtypes, singularities, or I/O failures instead of
panicking. In `*_test.v`, **never chain multiple `or { return }` blocks in one `fn test_*`
function**—the first early `return` makes all later assertions unreachable dead code:

```v ignore
// BAD: second check never runs if the first returns early
fn test_bad() {
	a := op_one() or { return }
	b := op_two() or { return } // unreachable on failure above!
}

// GOOD: isolate one failure case per test function, or assert errors explicitly
fn test_op_one_rejects_empty() {
	if _ := op_one() {
		assert false, 'expected error for empty input'
	}
}
```

### 4.6 Input, Overflow & Path-Traversal Safety
Validate shapes, strides, and `i64` element/byte-count overflows before allocation. Confine
archive/checkpoint entry paths against path traversal (`..` and absolute paths).

---

> Dependency note: VTL main requires VSL main (kernels from vsl 59ffeb00 used by
> `elementwise_fast.v`, and the AVX2 contiguous reductions from vsl f82e0e78 used by
> `stats/reduce_fast.v` and `reduction_fast.v`); `v.mod` still pins `vsl@v0.2.0-beta.3` until
> the next paired release bumps both (see `docs/PAIRED_RELEASES.md`).

## 5. Mandatory Local Verification & Resource Caps

Full `v test vtl` spikes **10–20+ GB RAM** (`docs/DEV_LIGHTWEIGHT.md`). `./bin/test` prevents
OOM by running heavy directories one file at a time (`autograd_tests`,
`autograd_tests/gate_iso`, `la`, `nn`, `nn/models`, `nn/internal`, `nn/layers`, `nn/loss`,
`nn/optimizers`, `stats`, `tests/core`, `datasets`, `fft`) and compiling examples individually
(`-no-parallel`). Before any local `v` invocation, check `pgrep -a -x v`, run **one V process at
a time**, and run from `/home/ulisesjcf/.vmodules`:

```bash
# 0. Ensure no competing V compiler process is active
pgrep -a -x v || true

# 1. Targeted unit/module test (2 GiB memory cap, zero swap, VJOBS=1)
systemd-run --user --scope --quiet --working-directory=/home/ulisesjcf/.vmodules \
  -p MemoryMax=2G -p MemorySwapMax=0 -p CPUQuota=150% /usr/bin/env VJOBS=1 \
  v -no-parallel -cc gcc test ./vtl/tests/core

# 2. Full scoped suite (releases compiler memory between packages)
systemd-run --user --scope --quiet --working-directory=/home/ulisesjcf/.vmodules \
  -p MemoryMax=4G -p MemorySwapMax=0 -p CPUQuota=150% /usr/bin/env VJOBS=1 VTL_NO_PARALLEL=1 \
  ./vtl/bin/test

# 3. Public docs, paired-release, Danger unit tests, formatting & Markdown checks
cd /home/ulisesjcf/.vmodules/vtl
python3 tools/audit_public_docs.py --summary   # MUST print missing_public_docs=0
python3 tools/test_check_paired_release.py
node --check dangerfile.js .github/danger/danger-core.mjs .github/danger/dangerfile.test.mjs
node --test .github/danger/dangerfile.test.mjs
systemd-run --user --scope --quiet --working-directory=/home/ulisesjcf/.vmodules \
  -p MemoryMax=2G -p MemorySwapMax=0 -p CPUQuota=150% /usr/bin/env VJOBS=1 \
  v -no-parallel -cc gcc fmt -verify vtl
systemd-run --user --scope --quiet --working-directory=/home/ulisesjcf/.vmodules \
  -p MemoryMax=2G -p MemorySwapMax=0 -p CPUQuota=150% /usr/bin/env VJOBS=1 \
  v -no-parallel -cc gcc check-md -hide-warnings ./vtl/AGENTS.md ./vtl/ROADMAP.md ./vtl/CONTRIBUTING.md ./vtl/docs/ARCHITECTURE.md
```

**Dir-mode `v test ./vtl/nn/models/` / `./vtl/nn/layers/` and the 2 GiB cap:** `v test <dir>`
batches up to 16 test files into one compile (`test_batch`), and that single V frontend process
reaches 1.3-2 GiB RSS, so the cap's OOM killer ends the run (rc=143, ~11 s). `-no-parallel` does
not affect batching. Prefix the command with `VTEST_NO_BATCH=1` (or `VTEST_BATCH_SIZE=1`) to
compile one file at a time inside the cap (verified: 20/21 `nn/models` and 22/26 `nn/layers`
files passed well past the old 11 s kill point); do not raise the cap.

**Public docs rule:** Every `pub fn|struct|interface|enum|type|const` outside `examples/**`,
`benchmarks/**`, `**/*_test.v`, `**/spv*.v`, `**/_cfun*.v`, `**/_ctypes*.v`, and `**/*.c.v` MUST
have an immediate `//` doc comment (skipping `@[...]` attributes).

**Benchmarks:** Never measure `v run`. Compile separately with `-prod -no-prod-options -cflags
-O3 -cflags -fno-lto` (plus `-cflags "-march=native"` for local CPU runs), run the binary
separately, pin `OPENBLAS_NUM_THREADS=1` / `VJOBS=1`, and verify Python helpers via:
`PYTHONPATH=/home/ulisesjcf/.vmodules/vtl/benchmarks/vs_numpy python3 -m unittest discover -s
benchmarks/vs_numpy -p 'test_*.py'`.
CI enforces a 3× CPU matmul slowdown budget vs NumPy in
`.github/workflows/benchmark-pr-comment.yml`.

---

## 6. Issue-First PR & Commit Hygiene

- Every new PR **MUST** reference a discussed GitHub issue (`Closes #<n>` or `Refs #<n>`) in its
  description, aligned with [`ROADMAP.md`](ROADMAP.md) and [GitHub Project
  #1](https://github.com/orgs/vlang-science/projects/1). Danger.js fails any PR without a linked issue.
- Write all commits, PR descriptions, docs, and code comments in English using imperative area
  prefixes (`nn:`, `autograd:`, `la:`, `docs:`, `ci:`, `tests:`, `bench:`).
- Follow [`CONTRIBUTING.md`](CONTRIBUTING.md) and
  [`.github/PULL_REQUEST_TEMPLATE.md`](.github/PULL_REQUEST_TEMPLATE.md) before opening a PR;
  never commit `node_modules/` or temporary build artifacts.
- Preserve existing validation worktrees outside the main clone if present on a maintainer
  machine; always branch from an up-to-date `main` before starting new work.

---

## 7. CI Enforcement Map

| Workflow | Trigger | What It Enforces |
|---|---|---|
| `.github/workflows/ci.yml` | PR / `main` / schedule | `shellcheck`, `test_check_paired_release.py`, `audit_public_docs.py --summary`, `v fmt -verify vtl`, Linux/macOS/Windows scoped `bin/test`, OpenCL & Vulkan smokes |
| `.github/workflows/docs-check.yml` | PR / `main` (always-run `Docs Check`) | `v check-md -hide-warnings` on changed Markdown + `audit_public_docs.py --summary` |
| `.github/workflows/danger.yml` | `pull_request_target` (fork-safe) | Requires linked GitHub issue (`fail`), warns on new top-level dirs/submodules, short body, oversized diff, missing `*_test.v` |
| `.github/workflows/benchmark-pr-comment.yml` | PR touching kernels/benchmarks | `-prod` benchmarks vs NumPy + 3× CPU matmul slowdown budget |
| `.github/workflows/paired-release.yml` | Version tags `v*` / dispatch | `check_paired_release.py` lockstep check against exact `vlang-science/vsl` tag |

> **Sync note:** If a PR explicitly approves and adds a new top-level directory, update
> `AGENTS.md`, `docs/ARCHITECTURE.md`, and `knownTopLevelDirs` in
> `.github/danger/danger-core.mjs` together.
