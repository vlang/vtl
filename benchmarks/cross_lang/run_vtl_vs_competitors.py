#!/usr/bin/env python3
"""Reproducible pinned cross-language benchmark suite: VTL vs NumPy vs C (-O3 -march=native)."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np

PIN_ENV = {
    **os.environ,
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VJOBS": "1",
}


def run_pinned(cmd: list[str], cwd: Path | None = None) -> str:
    full_cmd = ["taskset", "-c", "0", *cmd]
    res = subprocess.run(
        full_cmd,
        cwd=cwd,
        env=PIN_ENV,
        check=True,
        capture_output=True,
        text=True,
    )
    return res.stdout


def bench_numpy() -> dict[str, dict]:
    results: dict[str, dict] = {}

    # 1. Matmul f32 [512, 512] and [1024, 1024]
    for n, warmups, iters in [(512, 3, 10), (1024, 2, 5)]:
        i_idx = np.arange(n, dtype=np.int64)[:, None]
        j_idx = np.arange(n, dtype=np.int64)[None, :]
        a = (((i_idx * 17 + j_idx * 13) % 997) + 1).astype(np.float32) / 997.0
        b = (((i_idx * 7 + j_idx * 19) % 991) + 1).astype(np.float32) / 991.0
        for _ in range(warmups):
            _ = a @ b
        samples = []
        chk = 0.0
        mid = n * n // 2 + n // 2
        for _ in range(iters):
            t0 = time.perf_counter_ns()
            c = a @ b
            samples.append((time.perf_counter_ns() - t0) / 1e6)
            flat = c.ravel()
            chk += float(flat[0]) + float(flat[mid])
        mean_ms = float(np.mean(samples))
        min_ms = float(np.min(samples))
        gflops = (2.0 * n * n * n) / (mean_ms * 1e6)
        results[f"np_matmul_f32_{n}"] = {
            "mean_ms": mean_ms,
            "min_ms": min_ms,
            "metric": gflops,
            "unit": "GFLOP/s",
            "checksum": chk,
        }

    # 2. Conv2D f32 [4, 32, 28, 28] * [64, 32, 3, 3] (im2col via sliding_window_view + matmul)
    batch, in_ch, out_ch, h, w, k = 4, 32, 64, 28, 28, 3
    x = (((np.arange(batch * in_ch * h * w, dtype=np.int64) * 13) % 101 - 50).astype(np.float32) / 101.0).reshape(
        batch, in_ch, h, w
    )
    wt = (((np.arange(out_ch * in_ch * k * k, dtype=np.int64) * 7) % 37 - 18).astype(np.float32) / 37.0).reshape(
        out_ch, in_ch * k * k
    )
    bias = (np.arange(1, out_ch + 1, dtype=np.float32) / 64.0).reshape(1, out_ch, 1)

    def np_conv2d() -> np.ndarray:
        padded = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
        win = np.lib.stride_tricks.sliding_window_view(padded, (k, k), axis=(2, 3))
        # [B, C, H, W, k, k] -> [B, H*W, C*k*k]
        cols = win.transpose(0, 2, 3, 1, 4, 5).reshape(batch, h * w, in_ch * k * k)
        out = np.matmul(cols, wt.T).transpose(0, 2, 1) + bias
        return out.reshape(batch, out_ch, h, w)

    for _ in range(3):
        _ = np_conv2d()
    samples = []
    chk = 0.0
    for idx in range(10):
        t0 = time.perf_counter_ns()
        out = np_conv2d()
        samples.append((time.perf_counter_ns() - t0) / 1e6)
        if idx == 0:
            chk = float(np.sum(out, dtype=np.float64))
    mean_ms = float(np.mean(samples))
    min_ms = float(np.min(samples))
    flops = 2.0 * batch * out_ch * h * w * in_ch * k * k
    results["np_conv2d_f32"] = {
        "mean_ms": mean_ms,
        "min_ms": min_ms,
        "metric": flops / (mean_ms * 1e6),
        "unit": "GFLOP/s",
        "checksum": chk,
    }

    # 3. RMSNorm f32 [1, 8, 256, 64]
    total = 1 * 8 * 256 * 64
    xr = (((np.arange(total, dtype=np.int64) * 19) % 43 - 21).astype(np.float32) / 21.0).reshape(1, 8, 256, 64)
    wr = (0.5 + np.arange(64, dtype=np.float32) / 64.0)

    def np_rms_norm() -> np.ndarray:
        inv_rms = np.float32(1.0) / np.sqrt(np.mean(xr * xr, axis=-1, keepdims=True) + np.float32(1e-5))
        return xr * inv_rms * wr

    for _ in range(5):
        _ = np_rms_norm()
    samples = []
    chk = 0.0
    for idx in range(20):
        t0 = time.perf_counter_ns()
        out = np_rms_norm()
        samples.append((time.perf_counter_ns() - t0) / 1e6)
        if idx == 0:
            chk = float(np.sum(out, dtype=np.float64))
    mean_ms = float(np.mean(samples))
    results["np_rms_norm_f32"] = {
        "mean_ms": mean_ms,
        "min_ms": float(np.min(samples)),
        "metric": (2.0 * total * 4.0) / (mean_ms * 1e6),
        "unit": "GB/s",
        "checksum": chk,
    }

    # 4. Softmax f32 [1, 8, 256, 64]
    xs = (((np.arange(total, dtype=np.int64) * 17) % 37 - 18).astype(np.float32) / 18.0).reshape(1, 8, 256, 64)

    def np_softmax() -> np.ndarray:
        e = np.exp(xs - np.max(xs, axis=-1, keepdims=True))
        return e / np.sum(e, axis=-1, keepdims=True)

    for _ in range(5):
        _ = np_softmax()
    samples = []
    chk = 0.0
    for idx in range(20):
        t0 = time.perf_counter_ns()
        out = np_softmax()
        samples.append((time.perf_counter_ns() - t0) / 1e6)
        if idx == 0:
            chk = float(np.sum(out, dtype=np.float64))
    mean_ms = float(np.mean(samples))
    results["np_softmax_f32"] = {
        "mean_ms": mean_ms,
        "min_ms": float(np.min(samples)),
        "metric": (2.0 * total * 4.0) / (mean_ms * 1e6),
        "unit": "GB/s",
        "checksum": chk,
    }

    # 5. Causal SDPA f32 [1, 8, 256, 64]
    q = (((np.arange(total, dtype=np.int64) * 13) % 31 - 15).astype(np.float32) / 15.0).reshape(1, 8, 256, 64)
    k_t = (((np.arange(total, dtype=np.int64) * 17) % 29 - 14).astype(np.float32) / 14.0).reshape(1, 8, 256, 64)
    v_t = (((np.arange(total, dtype=np.int64) * 23) % 37 - 18).astype(np.float32) / 18.0).reshape(1, 8, 256, 64)
    mask = np.triu(np.full((256, 256), -1e9, dtype=np.float32), k=1)
    scale = np.float32(1.0 / np.sqrt(64.0))

    def np_sdpa() -> np.ndarray:
        scores = np.matmul(q, k_t.swapaxes(-1, -2)) * scale + mask
        e = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
        probs = e / np.sum(e, axis=-1, keepdims=True)
        return np.matmul(probs, v_t)

    for _ in range(3):
        _ = np_sdpa()
    samples = []
    chk = 0.0
    for idx in range(10):
        t0 = time.perf_counter_ns()
        out = np_sdpa()
        samples.append((time.perf_counter_ns() - t0) / 1e6)
        if idx == 0:
            chk = float(np.sum(out, dtype=np.float64))
    mean_ms = float(np.mean(samples))
    flops = 2.0 * 1 * 8 * 256 * 256 * 64
    results["np_causal_sdpa_f32"] = {
        "mean_ms": mean_ms,
        "min_ms": float(np.min(samples)),
        "metric": flops / (mean_ms * 1e6),
        "unit": "GFLOP/s",
        "checksum": chk,
    }
    return results


def parse_json_lines(stdout: str) -> dict[str, dict]:
    parsed: dict[str, dict] = {}
    for line in stdout.strip().splitlines():
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            row = json.loads(line)
            parsed[row["name"]] = row
    return parsed


def main() -> None:
    bench_dir = Path(__file__).resolve().parent
    repo_root = bench_dir.parent.parent
    vmodules_root = Path("/home/ulisesjcf/.vmodules")
    vtl_bin = Path("/tmp/vtl_cross_lang_bench")
    c_bin = Path("/tmp/c_cross_lang_bench")

    # Compile C reference binary
    subprocess.run(
        ["gcc", "-O3", "-march=native", str(bench_dir / "c_ref.c"), "-o", str(c_bin), "-lm"],
        check=True,
    )

    # Compile VTL benchmark binary inside mandatory systemd-run + flock scope
    v_env = {
        **PIN_ENV,
        "VMODULES": f"{repo_root.parent}:{vmodules_root}",
    }
    subprocess.run(
        [
            "flock",
            "/tmp/vlang_science_v.lock",
            "systemd-run",
            "--user",
            "--scope",
            "--quiet",
            "-p",
            "MemoryMax=2G",
            "-p",
            "MemorySwapMax=0",
            "-p",
            "CPUQuota=150%",
            "/usr/bin/env",
            "VJOBS=1",
            f"VMODULES={repo_root.parent}:{vmodules_root}",
            "v",
            "-prod",
            "-no-prod-options",
            "-cflags",
            "-O3",
            "-cflags",
            "-fno-lto",
            "-cflags",
            "-march=native",
            "-o",
            str(vtl_bin),
            str(bench_dir / "vtl_bench.v"),
        ],
        cwd=vmodules_root,
        env=v_env,
        check=True,
    )

    # Run NumPy in-process (when invoked via taskset -c 0) and external binaries pinned to CPU 0
    vtl_out = run_pinned([str(vtl_bin)])
    c_out = run_pinned([str(c_bin)])
    np_res = bench_numpy()

    vtl_res = parse_json_lines(vtl_out)
    c_res = parse_json_lines(c_out)

    # Verify checksum parity across VTL, NumPy, and C
    parity_checks = [
        ("la_matmul_f32_512", "np_matmul_f32_512", "c_matmul_f32_512", 1e-2),
        ("la_matmul_f32_1024", "np_matmul_f32_1024", "c_matmul_f32_1024", 1e-1),
        ("conv2d_f32_im2col_gemm", "np_conv2d_f32", None, 1.0),
        ("rms_norm_f32", "np_rms_norm_f32", "c_rms_norm_f32", 1.0),
        ("softmax_f32", "np_softmax_f32", "c_softmax_f32", 1e-1),
        ("tiled_causal_sdpa_f32", "np_causal_sdpa_f32", "c_causal_sdpa_f32", 1.0),
    ]
    for vk, nk, ck, tol in parity_checks:
        vc = vtl_res[vk]["checksum"]
        nc = np_res[nk]["checksum"]
        assert abs(vc - nc) <= tol, f"Parity mismatch {vk}: VTL={vc} vs NumPy={nc}"
        if ck is not None:
            cc = c_res[ck]["checksum"]
            assert abs(vc - cc) <= tol, f"Parity mismatch {vk}: VTL={vc} vs C={cc}"

    # Build Markdown report
    lines = [
        "# Cross-Language Benchmark Results (`VTL` vs `NumPy` vs `C -O3 -march=native`)",
        "",
        f"- **Platform:** `{platform.platform()}` (`{platform.machine()}`)",
        f"- **Python / NumPy:** `Python {platform.python_version()}` / `NumPy {np.__version__}`",
        "- **Pinning:** `taskset -c 0`, `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `VJOBS=1`",
        "- **VTL Build:** `v -prod -no-prod-options -cflags -O3 -cflags -fno-lto -cflags \"-march=native\"`",
        "- **C Build:** `gcc -O3 -march=native -lm`",
        "",
        "## Matrix Multiplication (`f32`, single-core pinned)",
        "",
        "| Operation | Shape | VTL (ms) | VTL Metric | NumPy 2.5.5 (ms) | C `-O3 -march=native` (ms) | VTL vs NumPy |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]

    for n in [512, 1024]:
        la_r = vtl_res[f"la_matmul_f32_{n}"]
        np_r = np_res[f"np_matmul_f32_{n}"]
        c_r = c_res[f"c_matmul_f32_{n}"]
        ratio = np_r["mean_ms"] / la_r["mean_ms"]
        lines.append(
            f"| `la.matmul[f32]` | `{n}x{n}` | {la_r['mean_ms']:.3f} | {la_r['metric']:.2f} GFLOP/s | {np_r['mean_ms']:.3f} ({np_r['metric']:.2f} GFLOP/s) | {c_r['mean_ms']:.3f} ({c_r['metric']:.2f} GFLOP/s) | **{ratio:.2f}x** |"
        )
        ag_fwd = vtl_res[f"autograd_matmul_fwd_f32_{n}"]
        ag_bwd = vtl_res[f"autograd_matmul_fwdbwd_f32_{n}"]
        lines.append(
            f"| `autograd.Variable.matmul[f32]` (fwd) | `{n}x{n}` | {ag_fwd['mean_ms']:.3f} | {ag_fwd['metric']:.2f} GFLOP/s | {np_r['mean_ms']:.3f} | - | {np_r['mean_ms'] / ag_fwd['mean_ms']:.2f}x |"
        )
        lines.append(
            f"| `autograd.Variable.matmul[f32]` (fwd+bwd) | `{n}x{n}` | {ag_bwd['mean_ms']:.3f} | {ag_bwd['metric']:.2f} GFLOP/s | - | - | - |"
        )

    conv_before = vtl_res["conv2d_f32_scalar_before"]
    conv_after = vtl_res["conv2d_f32_im2col_gemm"]
    conv_np = np_res["np_conv2d_f32"]
    conv_speedup = conv_before["mean_ms"] / conv_after["mean_ms"]
    lines.extend([
        "",
        "## Conv2D (`f32`, `[4, 32, 28, 28] * [64, 32, 3, 3]`, pad=1, stride=1)",
        "",
        "| Implementation | Mean (ms) | Min (ms) | Throughput | Speedup vs Scalar Before |",
        "|---|---:|---:|---:|---:|",
        f"| VTL `Conv2D f32` (7-deep scalar before) | {conv_before['mean_ms']:.3f} | {conv_before['min_ms']:.3f} | {conv_before['metric']:.2f} GFLOP/s | 1.00x |",
        f"| VTL `Conv2D f32` (`im2col` + AVX2 `sgemm`) | {conv_after['mean_ms']:.3f} | {conv_after['min_ms']:.3f} | {conv_after['metric']:.2f} GFLOP/s | **{conv_speedup:.2f}x** |",
        f"| NumPy {np.__version__} (`sliding_window_view` + `matmul`) | {conv_np['mean_ms']:.3f} | {conv_np['min_ms']:.3f} | {conv_np['metric']:.2f} GFLOP/s | {conv_before['mean_ms'] / conv_np['mean_ms']:.2f}x |",
        "",
        "## LLM Primitives (`f32`, `[1, 8, 256, 64]`)",
        "",
        "| Operation | VTL (ms) | VTL Metric | NumPy 2.5.5 (ms) | C `-O3 -march=native` (ms) | VTL vs NumPy |",
        "|---|---:|---:|---:|---:|---:|",
    ])

    for name, vk, nk, ck in [
        ("RMSNorm (`[64]`)", "rms_norm_f32", "np_rms_norm_f32", "c_rms_norm_f32"),
        ("Softmax (`dim=-1`)", "softmax_f32", "np_softmax_f32", "c_softmax_f32"),
        ("Tiled Causal SDPA", "tiled_causal_sdpa_f32", "np_causal_sdpa_f32", "c_causal_sdpa_f32"),
    ]:
        vr = vtl_res[vk]
        nr = np_res[nk]
        cr = c_res[ck]
        lines.append(
            f"| {name} | {vr['mean_ms']:.3f} | {vr['metric']:.2f} {vr['unit']} | {nr['mean_ms']:.3f} ({nr['metric']:.2f} {nr['unit']}) | {cr['mean_ms']:.3f} ({cr['metric']:.2f} {cr['unit']}) | **{nr['mean_ms'] / vr['mean_ms']:.2f}x** |"
        )

    st_s = vtl_res["safetensors_save_f32_64mib"]
    st_l = vtl_res["safetensors_load_f32_64mib"]
    lines.extend([
        "",
        "## Safetensors I/O Throughput (`64 MiB` `f32` `[4096, 4096]`)",
        "",
        "| Operation | Mean (ms) | Min (ms) | Throughput (MB/s) |",
        "|---|---:|---:|---:|",
        f"| `save_safetensors[f32]` | {st_s['mean_ms']:.3f} | {st_s['min_ms']:.3f} | **{st_s['metric']:.1f} MB/s** |",
        f"| `load_safetensors[f32]` | {st_l['mean_ms']:.3f} | {st_l['min_ms']:.3f} | **{st_l['metric']:.1f} MB/s** |",
        "",
    ])

    report = "\n".join(lines)
    (bench_dir / "RESULTS.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
