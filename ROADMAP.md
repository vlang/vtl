# VTL Roadmap

> **How to contribute to this roadmap:** Pick an open scoped issue below—or open a new feature issue using the [Feature Request template](.github/ISSUE_TEMPLATE/feature-request.yml)—and align on scope and module placement with maintainers **before writing code or opening a PR**. Newly opened PRs without an issue link (`Closes #n` / `Refs #n`) are automatically closed (exempting bots). Active planning across `vlang-science/vsl` and `vlang-science/vtl` is tracked on **[GitHub Project #1 (Vlang ML Roadmap)](https://github.com/orgs/vlang-science/projects/1)**, **[Project #2 (VSL Scientific Computing & Numerics)](https://github.com/orgs/vlang-science/projects/2)**, and **[Project #3 (VTL Core, NumPy Parity & Tooling)](https://github.com/orgs/vlang-science/projects/3)**. See [`AGENTS.md`](AGENTS.md), [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), and [`CONTRIBUTING.md`](CONTRIBUTING.md).

**Repository:** [vlang-science/vtl](https://github.com/vlang-science/vtl) · **VSL Backend:**
[vlang-science/vsl](https://github.com/vlang-science/vsl) · **ML Status Notes:**
[`docs/ML_ROADMAP.md`](docs/ML_ROADMAP.md) · **Parity Trackers:**
[`docs/NUMPY_PARITY.md`](docs/NUMPY_PARITY.md) ·
[`docs/PYTORCH_PARITY.md`](docs/PYTORCH_PARITY.md)

---

## Recently Shipped Milestones

- **Paired `v0.2.0-beta.4` Release (#1021, 2026-12-09):** Published lockstep with
  `vlang-science/vsl` `v0.2.0-beta.4` (`vsl@v0.2.0-beta.4`), aligning vectorized VSL `float`
  unitary kernels and AVX2 contiguous reductions.
- **NumPy & Array API Parity Wave (#1024–#1027):** Integrated 64 community PRs adding math,
  signal/window, and complex helpers (#1024); manipulation, indexing, broadcast, and sort helpers
  (#1025); creation, diagonal, triangular, set, and diff helpers (#1026); and polynomials, einsum
  products, stats, dtype inspection, bitwise helpers, and `docs/NUMPY_PARITY.md` updates (#1027).
- **Unified Portal & Governance (#1019, #1023):** Migrated public documentation and API reference
  to [`vlang-science.github.io/vtl/`](https://vlang-science.github.io/vtl/), adopted the
  transparent vector brand logo, and enabled fork-safe auto-close for newly opened unlinked PRs.
- **Public Documentation Zero Debt (`142d6856`):** Achieved `missing_public_docs=0` across all
  public VTL declarations via `tools/audit_public_docs.py`.
- **Tensor Core, Shape & Sparse Foundations:**
  - Owning contiguous tensor clones (`#911`)
  - Audited tensor shape operator semantics and contract tests (`#930`,
    [`docs/OPERATOR_SEMANTICS.md`](docs/OPERATOR_SEMANTICS.md))
  - Validated COO sparse tensor format with dense round-trip (`#906`)
  - BLAS `dgemm` acceleration for complex128 matrix multiplication (`#902`)
- **Autograd, Mixed Precision & Optimizers:**
  - Differentiable masked sum gate (`#915`)
  - Backend-independent `GradScaler` in `amp/` (`#912`)
  - Validated per-group learning-rate scheduler step helper (`#907`)
- **Data, Profiling, Quantization & Accelerators:**
  - Bounded prefetch `DataLoader` worker (`#913`)
  - Opt-in CPU timing and memory profiler in `profiler/` (`#908`)
  - INT8 quantization and CUDA INT8 Conv2D inference (`#903`)
  - Vulkan `f32` sequential ReLU/Sigmoid inference residency (`#797`, closed)
  - CUDA forward/backward (`Linear`, `Conv2D`, `BatchNorm2D`, `MaxPool2D`, `f64` `Dropout`) and
    persistent `DeviceSession` Adam slots (`docs/DEVICE_MEMORY.md`)
- **Benchmarks:** Matched VTL vs PyTorch CPU benchmark pair (`#905`) and matched `tanh` workload
  in `benchmarks/vs_numpy/` (`#925`).
- **Parity Wave (merged 2026-11-30):**
  - PyTorch-side: bidirectional stacked LSTM (`#916`), unified device naming (`#917`),
    analytic `jacobian`/`jvp` (`#919`, `#932`), graph lifecycle controls (`#920`),
    resident CUDA Adam state (`#923`), whole-model `Sequential` INT8 conversion (`#924`),
    checkpoint migration and map-location policy (`#926`), fused elementwise plans (`#922`),
    autocast policy (`#931`), portable `.npy` weight export (`#914`), OpenCL support
    matrix (`#921`)
  - NumPy-side: complex matmul as three real products (`#904`), borrowed buffer views
    (`#909`), non-numeric dtype policy (`#910`), optional HDF5 boundary (`#918`), reduced
    complex QR (`#927`), shared creation options (`#928`), CSR container (`#929`)

---

## Active Priority Tracks

1. **Unified NumPy & PyTorch Benchmark Matrix (`#729`, `#771`):** Reproducible `-prod` CPU/GPU
   benchmark comparisons across NumPy and PyTorch with automated PR regression checks.
2. **GPU Optimization, OpenCL & Execution Planning (`#758`, `#750`, `#740`, `#741`):** Resident
   CUDA optimizer state across steps, OpenCL/VCL tensor compute and NN dispatch, graph
   capture/fusion, and tensor memory planning.
3. **PyTorch Autograd, NN & Data Parity (`#733`, `#734`, `#736`, `#738`, `#742`, `#784`):**
   Higher-order autograd, functional transforms, stacked recurrent layers, optimizer schedulers,
   worker prefetching, and distributed/mixed-precision primitives.
4. **Maintainer DX & Paired Releases:** Keep `vtl` and `vsl` lockstep-validated via
   `tools/check_paired_release.py` and synced across `vlang-science` Projects `#1`–`#3`.

---

## Open Scoped Issues by Domain

Every open feature issue below maps to canonical existing directories (`AGENTS.md`,
`docs/ARCHITECTURE.md`). Do not introduce new top-level directories without explicit issue
approval.

### Tensor Core, Creation, Dtypes & Complex
| Issue | Scope | Canonical Target |
|---|---|---|
| [#718](https://github.com/vlang-science/vtl/issues/718) | Unify dtype and device options for tensor creation (shared `*_on` options landed in [#928](https://github.com/vlang-science/vtl/pull/928)) | Root `vtl` (`creation.v`) |
| [#722](https://github.com/vlang-science/vtl/issues/722) | Expand complex tensor and linear algebra coverage | `la/`, root `complex.v` |
| [#728](https://github.com/vlang-science/vtl/issues/728) | Define structured-array and table interoperability scope | Companion package boundary ([ADR-0001](docs/adr/0001-structured-array-boundary.md)) |
| [#731](https://github.com/vlang-science/vtl/issues/731) | Complete PyTorch tensor operator semantics audit | [`docs/OPERATOR_SEMANTICS.md`](docs/OPERATOR_SEMANTICS.md), `tests/core/` |
| [#747](https://github.com/vlang-science/vtl/issues/747) | Define non-numeric NumPy dtype support | `npy/` |
| [#748](https://github.com/vlang-science/vtl/issues/748) | Add explicit array interoperability APIs | `storage/`, root `vtl` |

### Autograd, Masked Arrays & Functional Transforms
| Issue | Scope | Canonical Target |
|---|---|---|
| [#727](https://github.com/vlang-science/vtl/issues/727) | Connect masked arrays to autograd and neural networks | `autograd/`, `nn/` |
| [#733](https://github.com/vlang-science/vtl/issues/733) | Add higher-order autograd (graph controls landed in [#920](https://github.com/vlang-science/vtl/pull/920)) | `autograd/` |
| [#784](https://github.com/vlang-science/vtl/issues/784) | Add functional tensor transforms | `autograd/`, root `functional.v` |

### Neural Networks, Optimizers, AMP & Quantization
| Issue | Scope | Canonical Target |
|---|---|---|
| [#734](https://github.com/vlang-science/vtl/issues/734) | Add stacked recurrent APIs (bidirectional LSTM landed in [#916](https://github.com/vlang-science/vtl/pull/916)) | `nn/layers/`, `nn/gates/layers/` |
| [#736](https://github.com/vlang-science/vtl/issues/736) | Integrate schedulers and complete optimizer parity | `nn/optimizers/` |
| [#742](https://github.com/vlang-science/vtl/issues/742) | Add distributed training and mixed-precision primitives | `amp/` |

### Data, Interop, Checkpoints & Sparse
| Issue | Scope | Canonical Target |
|---|---|---|
| [#738](https://github.com/vlang-science/vtl/issues/738) | Add worker loading, prefetch and pinned-memory batches | `datasets/` |
| [#739](https://github.com/vlang-science/vtl/issues/739) | Add device remapping (legacy migration landed in [#926](https://github.com/vlang-science/vtl/pull/926)) | `nn/models/` |
| [#743](https://github.com/vlang-science/vtl/issues/743) | Expand VTL model interoperability and deployment | `nn/models/` |
| [#746](https://github.com/vlang-science/vtl/issues/746) | Add sparse tensor formats and operations | `sparse/` |
| [#779](https://github.com/vlang-science/vtl/issues/779) | Add optional HDF5 tensor interoperability | `docs/adr/` boundary policy |

### Devices, CUDA, OpenCL & ARM GPU
| Issue | Scope | Canonical Target |
|---|---|---|
| [#732](https://github.com/vlang-science/vtl/issues/732) | Define a unified PyTorch-style dtype and device model (device naming landed in [#917](https://github.com/vlang-science/vtl/pull/917)) | Root `vtl`, `storage/` |
| [#750](https://github.com/vlang-science/vtl/issues/750) | Expand OpenCL tensor compute and neural-network dispatch | `tensor_vcl*`, `storage/` |
| [#758](https://github.com/vlang-science/vtl/issues/758) | Keep CUDA optimizer state resident across training steps (opt-in Adam landed in [#923](https://github.com/vlang-science/vtl/pull/923)) | `autograd_cuda/`, `nn/optimizers/` |
| [#63](https://github.com/vlang-science/vtl/issues/63) | ARM GPU support (Android, iOS, embedded; requires hardware validation) | `storage/`, backend hooks |

### Graph Fusion, Profiling & Benchmarks
| Issue | Scope | Canonical Target |
|---|---|---|
| [#740](https://github.com/vlang-science/vtl/issues/740) | Add graph capture and fused tensor execution (replayable elementwise plans landed in [#922](https://github.com/vlang-science/vtl/pull/922)) | `autograd/`, `nn/` |
| [#741](https://github.com/vlang-science/vtl/issues/741) | Add tensor memory planning and profiling tools | `profiler/`, `storage/` |
| [#729](https://github.com/vlang-science/vtl/issues/729) | Publish a reproducible NumPy backend benchmark matrix | `benchmarks/vs_numpy/` |
| [#771](https://github.com/vlang-science/vtl/issues/771) | Add matched VTL and PyTorch benchmarks | `benchmarks/` |

---

## Project Board Synchronization

All open and closed roadmap items across `vlang-science/vsl` and `vlang-science/vtl` are tracked across the organization GitHub Projects:

- **[Project #1 — Vlang ML Roadmap](https://github.com/orgs/vlang-science/projects/1)**
- **[Project #2 — VSL Scientific Computing & Numerics](https://github.com/orgs/vlang-science/projects/2)**
- **[Project #3 — VTL Core, NumPy Parity & Tooling](https://github.com/orgs/vlang-science/projects/3)**

---

## Cross-Repository Dependencies (`vsl` ↔ `vtl`)

| Dependency | Repo | Status |
|---|---|---|
| VSL linear algebra, BLAS/LAPACK & AVX2 `sgemm` | [vlang-science/vsl](https://github.com/vlang-science/vsl) | Shipped (`#628` AVX2+FMA `sgemm`) |
| VSL CUDA (`vsl/cuda`, cuBLAS/cuDNN) | [vlang-science/vsl](https://github.com/vlang-science/vsl) | Shipped (`#280`); GPU memory pool (`#526`) & CUDA LayerNorm (`#550`) active |
| VSL Vulkan compute (`vsl/vulkan`) | [vlang-science/vsl](https://github.com/vlang-science/vsl) | Shipped (`#283`–`#284`, `adam_step` `#305`) |
| VSL OpenCL (`vsl/vcl`) | [vlang-science/vsl](https://github.com/vlang-science/vsl) | VSL kernels exist; VTL dispatch open in `#750` |
| Paired release manifest gate | [vlang-science/vtl](https://github.com/vlang-science/vtl) | Enforced by `tools/check_paired_release.py` & `.github/workflows/paired-release.yml` |

---

## Benchmark Strategy

All benchmarks compare VTL against NumPy and PyTorch using equivalent inputs, dtypes, and thread
limits (`OPENBLAS_NUM_THREADS` / `VJOBS`):

```v ignore
import vtl
import vtl.la

a := vtl.random[f64](0.0, 1.0, [1024, 1024], vtl.TensorData{})
b := vtl.random[f64](0.0, 1.0, [1024, 1024], vtl.TensorData{})
_ = la.matmul(a, b)!
```

- **Compile separately with `-prod`:** Never time `v run`; compile with `-prod -no-prod-options
  -cflags -O3 -cflags -fno-lto` (plus `-cflags "-march=native"` locally) and execute the binary
  separately.
- **CI Budget Gate:** `.github/workflows/benchmark-pr-comment.yml` runs matched VTL vs NumPy
  workloads and fails if `f32` or `f64` CBLAS 512×512 GEMM is more than **3× slower** than NumPy
  (unless labeled `performance-exempt`).
