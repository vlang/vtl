# Cross-Language Benchmark Results (`VTL` vs `NumPy` vs `C -O3 -march=native`)

- **Platform:** `Linux-7.3.8-arch1-1-x86_64-with-glibc2.44` (`x86_64`)
- **Python / NumPy:** `Python 3.14.10` / `NumPy 2.5.5`
- **Pinning:** `taskset -c 0`, `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `VJOBS=1`
- **VTL Build:** `v -prod -no-prod-options -cflags -O3 -cflags -fno-lto -cflags "-march=native"`
- **C Build:** `gcc -O3 -march=native -lm`

## Matrix Multiplication (`f32`, single-core pinned)

| Operation | Shape | VTL (ms) | VTL Metric | NumPy 2.5.5 (ms) | C `-O3 -march=native` (ms) | VTL vs NumPy |
|---|---|---:|---:|---:|---:|---:|
| `la.matmul[f32]` | `512x512` | 1.984 | 135.32 GFLOP/s | 35.024 (7.66 GFLOP/s) | 6.003 (44.72 GFLOP/s) | **17.66x** |
| `autograd.Variable.matmul[f32]` (fwd) | `512x512` | 2.110 | 127.22 GFLOP/s | 35.024 | - | 16.60x |
| `autograd.Variable.matmul[f32]` (fwd+bwd) | `512x512` | 6.462 | 124.62 GFLOP/s | - | - | - |
| `la.matmul[f32]` | `1024x1024` | 16.150 | 132.97 GFLOP/s | 276.786 (7.76 GFLOP/s) | 61.193 (35.09 GFLOP/s) | **17.14x** |
| `autograd.Variable.matmul[f32]` (fwd) | `1024x1024` | 16.534 | 129.88 GFLOP/s | 276.786 | - | 16.74x |
| `autograd.Variable.matmul[f32]` (fwd+bwd) | `1024x1024` | 55.726 | 115.61 GFLOP/s | - | - | - |

## Conv2D (`f32`, `[4, 32, 28, 28] * [64, 32, 3, 3]`, pad=1, stride=1)

| Implementation | Mean (ms) | Min (ms) | Throughput | Speedup vs Scalar Before |
|---|---:|---:|---:|---:|
| VTL `Conv2D f32` (7-deep scalar before) | 46.366 | 46.060 | 2.49 GFLOP/s | 1.00x |
| VTL `Conv2D f32` (`im2col` + AVX2 `sgemm`) | 1.590 | 1.440 | 72.73 GFLOP/s | **29.17x** |
| NumPy 2.5.5 (`sliding_window_view` + `matmul`) | 34.064 | 33.909 | 3.39 GFLOP/s | 1.36x |

## LLM Primitives (`f32`, `[1, 8, 256, 64]`)

| Operation | VTL (ms) | VTL Metric | NumPy 2.5.5 (ms) | C `-O3 -march=native` (ms) | VTL vs NumPy |
|---|---:|---:|---:|---:|---:|
| RMSNorm (`[64]`) | 0.203 | 5.15 GB/s | 0.128 (8.18 GB/s) | 0.065 (16.12 GB/s) | **0.63x** |
| Softmax (`dim=-1`) | 0.351 | 2.99 GB/s | 0.323 (3.24 GB/s) | 0.369 (2.85 GB/s) | **0.92x** |
| Tiled Causal SDPA | 4.652 | 14.43 GFLOP/s | 23.041 (2.91 GFLOP/s) | 6.810 (9.86 GFLOP/s) | **4.95x** |

## Safetensors I/O Throughput (`64 MiB` `f32` `[4096, 4096]`)

| Operation | Mean (ms) | Min (ms) | Throughput (MB/s) |
|---|---:|---:|---:|
| `save_safetensors[f32]` | 52.436 | 51.791 | **1220.5 MB/s** |
| `load_safetensors[f32]` | 50.944 | 47.681 | **1256.3 MB/s** |
