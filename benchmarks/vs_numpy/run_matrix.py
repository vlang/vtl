#!/usr/bin/env python3
"""Single entry point for the reproducible VTL benchmark matrix (#729, #771).

The script compiles each VTL benchmark driver with `-prod` *before* timing,
runs the matching NumPy/PyTorch baseline drivers that already live in this
directory, validates checksums, and emits one machine-readable JSON file and
one Markdown table. It wires the existing drivers; it does not replace them.

Design rules:
  * Timing is done by the existing drivers (their own warmups and iterations).
    This script adds process-level repetitions: `--warmup-runs` discarded
    executions followed by `--reps` recorded executions of each driver. Each
    case reports the median of the per-run times plus min/max and the
    relative spread across those executions.
  * Every compared case carries checksum validation (`correctness_status`).
  * A backend or library that is not available (torch, LAPACKE, CUDA, ...)
    produces an explicit `skipped` record with a reason. No numbers are
    invented, and a missing baseline never hides the VTL measurement.
  * Ratios are reported exactly as measured: `<baseline>_over_vtl` is the
    baseline time divided by the VTL time (values above 1 mean the VTL run
    took less time on that host for that case). Nothing here is a general
    performance claim.

Example (from the repository root, with V on PATH and `vtl` resolvable via
VMODULES):

    python3 benchmarks/vs_numpy/run_matrix.py --quick --out-dir /tmp/vtl-matrix
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import platform
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_matmul_perf import environment_metadata  # noqa: E402

SCHEMA_VERSION = 3
HERE = Path(__file__).resolve().parent
NUM = r"([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)"


# --------------------------------------------------------------------------
# Parsed cases
# --------------------------------------------------------------------------


@dataclass
class Case:
    """One measured case from one execution of one driver."""

    operation: str
    dtype: str
    shape: tuple[int, ...]
    ms: float
    checksum: float | None
    label: str = ""
    stddev_ms: float | None = None

    @property
    def key(self) -> tuple:
        return (self.operation, self.dtype, self.shape, self.label)


def _dtype_in(text: str, default: str = "f64") -> str:
    match = re.search(r"\b(f32|f64|float32|float64|i8|i16|i32|i64)\b", text)
    if not match:
        return default
    return {"float32": "f32", "float64": "f64"}.get(match.group(1), match.group(1))


def _section(text: str, marker: str, nth: int = 0) -> str:
    """Return the nth chunk of text that starts at a line containing marker."""
    starts = [m.start() for m in re.finditer(re.escape(marker), text)]
    if len(starts) <= nth:
        raise ValueError(f"section '{marker}' #{nth} not found")
    end = starts[nth + 1] if len(starts) > nth + 1 else len(text)
    return text[starts[nth] : end]


def parse_inline(source: str) -> Callable[[str], list[Case]]:
    """`<source> <label> | X ms [| checksum Y]` with optional `checksum: Y` next line."""
    head = re.compile(
        rf"^{source} (?P<label>.+?)\s*\|\s*{NUM} ms(?:\s*\|\s*checksum\s+{NUM})?\s*$"
    )
    tail = re.compile(rf"^checksum:\s*{NUM}\s*$")

    def parse(text: str) -> list[Case]:
        lines = text.splitlines()
        cases = []
        for index, line in enumerate(lines):
            match = head.match(line.strip())
            if not match:
                continue
            checksum = match.group(3)
            if checksum is None and index + 1 < len(lines):
                follow = tail.match(lines[index + 1].strip())
                checksum = follow.group(1) if follow else None
            label = match.group("label")
            words = label.split()
            sizes = [int(w) for w in words if w.isdigit()]
            cases.append(
                Case(
                    operation=words[0],
                    dtype=_dtype_in(label),
                    shape=tuple(sizes[:1]),
                    ms=float(match.group(2)),
                    checksum=float(checksum) if checksum is not None else None,
                    label=label,
                )
            )
        return cases

    return parse


def parse_underscore(source: str, operations: tuple[str, ...]) -> Callable[[str], list[Case]]:
    """`<source>_<op> | n | ms | checksum=Y` rows (stats, tanh, variance)."""
    row = re.compile(
        rf"^\s*{source}_(\w+)\s*\|\s*(\d+)\s*\|\s*{NUM}\s*\|\s*checksum={NUM}\s*$"
    )

    def parse(text: str) -> list[Case]:
        cases = []
        for line in text.splitlines():
            match = row.match(line)
            if match and match.group(1) in operations:
                cases.append(
                    Case(match.group(1), "f64", (int(match.group(2)),), float(match.group(3)),
                         float(match.group(4)))
                )
        return cases

    return parse


def parse_variance_vtl(text: str) -> list[Case]:
    row = re.compile(rf"^\s*(\d+)\s*\|\s*{NUM}\s*\|\s*{NUM}\s*$")
    return [
        Case("variance", "f64", (int(m.group(1)),), float(m.group(2)), float(m.group(3)))
        for m in (row.match(line) for line in text.splitlines())
        if m
    ]


def parse_svd(text: str) -> list[Case]:
    row = re.compile(rf"^\s*(\d+)x(\d+)\s*\|\s*{NUM}\s*\|\s*{NUM}\s*$")
    return [
        Case("reduced_svd", "f64", (int(m.group(1)), int(m.group(2))), float(m.group(3)),
             float(m.group(4)))
        for m in (row.match(line) for line in text.splitlines())
        if m
    ]


def parse_conv2d_vtl(text: str) -> list[Case]:
    cases = []
    lines = text.splitlines()
    for index, line in enumerate(lines):
        match = re.match(rf"^conv2d( f32)?\s*\|\s*([^|]+?)\s*\|\s*{NUM}\s*\|", line)
        if match and index + 1 < len(lines):
            follow = re.match(rf"^Checksum:\s*{NUM}", lines[index + 1])
            if follow:
                cases.append(
                    Case("conv2d", "f32" if match.group(1) else "f64", (), float(match.group(3)),
                         float(follow.group(1)), label=match.group(2))
                )
    return cases


def parse_conv2d_numpy(text: str) -> list[Case]:
    row = re.compile(rf"^conv2d float(32|64)\s*\|\s*([^|]+?)\s*\|\s*{NUM}\s*\|\s*{NUM}\s*$")
    return [
        Case("conv2d", "f" + m.group(1), (), float(m.group(3)), float(m.group(4)),
             label=m.group(2))
        for m in (row.match(line) for line in text.splitlines())
        if m
    ]


def parse_vector_norm_vtl(text: str) -> list[Case]:
    match = re.search(rf"vector_norm_axes\s*\|\s*(\d+) f64\s*\|\s*{NUM}\s*\|", text)
    cs = re.search(rf"^checksum:\s*{NUM}", text, flags=re.MULTILINE)
    if not match or not cs:
        return []
    return [Case("vector_norm", "f64", (int(match.group(1)),), float(match.group(2)),
                 float(cs.group(1)))]


def parse_vector_norm_numpy(text: str) -> list[Case]:
    return [
        Case("vector_norm", c.dtype, c.shape, c.ms, c.checksum)
        for c in parse_inline("numpy")(text)
    ]


def parse_hypergeometric_vtl(text: str) -> list[Case]:
    match = re.search(rf"hypergeometric\s*\|\s*(\d+) samples[^|]*\|\s*{NUM}\s*\|", text)
    cs = re.search(rf"^checksum:\s*{NUM}", text, flags=re.MULTILINE)
    if not match or not cs:
        return []
    return [Case("hypergeometric", "i64", (int(match.group(1)),), float(match.group(2)),
                 float(cs.group(1)))]


def parse_hypergeometric_numpy(text: str) -> list[Case]:
    match = re.search(rf"NumPy hypergeometric mean:\s*{NUM} ms", text)
    cs = re.search(rf"^checksum:\s*{NUM}", text, flags=re.MULTILINE)
    if not match or not cs:
        return []
    return [Case("hypergeometric", "i64", (100_000,), float(match.group(1)), float(cs.group(1)))]


def parse_multi_dot(text: str) -> list[Case]:
    row = re.compile(rf"^([a-z][a-z_-]*)\s*\|\s*{NUM}\s*\|\s*{NUM}\s*$")
    return [
        Case(m.group(1), "f64", (400, 40, 4000, 40), float(m.group(2)), float(m.group(3)))
        for m in (row.match(line.strip()) for line in text.splitlines())
        if m
    ]


def parse_quantile(prefix: str) -> Callable[[str], list[Case]]:
    row = re.compile(rf"^(\S*{prefix}\S*)\s*\|\s*(\d+)\s*\|\s*{NUM}\s*\|\s*{NUM}\s*$", re.I)

    def parse(text: str) -> list[Case]:
        return [
            Case("quantile", "f64", (int(m.group(2)),), float(m.group(3)), float(m.group(4)))
            for m in (row.match(line.strip()) for line in text.splitlines())
            if m
        ]

    return parse


def parse_histogram2d(text: str) -> list[Case]:
    header = re.search(r"samples=(\d+) bins=(\d+)x(\d+)", text)
    values = re.search(rf"median_ms={NUM}\s+weighted_checksum={NUM}", text)
    if not header or not values:
        return []
    return [Case("histogram2d", "f64", (int(header.group(1)), int(header.group(2)),
                                         int(header.group(3))), float(values.group(1)),
                 float(values.group(2)))]


def parse_fft(dtype: str, nth: int) -> Callable[[str], list[Case]]:
    def parse(text: str) -> list[Case]:
        marker = "rfft" if "rfft" in text else "FFT"
        chunk = _section(text, marker, nth)
        cases = []
        for line in chunk.splitlines():
            parts = line.strip().split(",")
            if len(parts) == 9 and parts[0] in ("contiguous", "strided"):
                cases.append(
                    Case("rfft_" + parts[0], dtype, (int(parts[1]),), float(parts[4]) / 1000.0,
                         float(parts[8]), stddev_ms=None)
                )
        return cases

    return parse


def parse_bce(text: str) -> list[Case]:
    """`<name> | X ms` followed by `checksum: Y` for both VTL and NumPy."""
    lines = text.splitlines()
    cases = []
    for index, line in enumerate(lines):
        match = re.search(rf"\|\s*{NUM}\s*ms\s*$", line)
        if not match:
            continue
        checksum = None
        if index + 1 < len(lines):
            follow = re.match(rf"^checksum:\s*{NUM}\s*$", lines[index + 1].strip())
            if follow:
                checksum = float(follow.group(1))
        cases.append(Case("bce_with_logits", "f64", (), float(match.group(1)), checksum))
    return cases


def parse_histogram2d_density(text: str) -> list[Case]:
    """`(current_)median_ms=` and `(current_)weighted_checksum=` rows."""
    cases = []
    bins: tuple[int, ...] = ()
    median = None
    for line in text.splitlines():
        shape_match = re.search(r"bins=(\d+)x(\d+)", line)
        if shape_match:
            bins = (int(shape_match.group(1)), int(shape_match.group(2)))
        median_match = re.search(rf"(?:^|\s)(?:current_)?median_ms={NUM}", line)
        if median_match:
            median = float(median_match.group(1))
        checksum_match = re.search(rf"(?:^|\s)(?:current_)?weighted_checksum={NUM}", line)
        if checksum_match and median is not None:
            cases.append(
                Case("histogram2d_density", "f64", bins, median, float(checksum_match.group(1)))
            )
            median = None
    return cases


def parse_cfft_f32(text: str) -> list[Case]:
    """`layout,size,iterations,samples,median_us,min_us,max_us,max_abs_error,checksum`."""
    cases = []
    for line in text.splitlines():
        parts = line.strip().split(",")
        if len(parts) != 9 or parts[0] not in ("contiguous", "strided"):
            continue
        try:
            size = int(parts[1])
            median_us = float(parts[4])
            checksum = float(parts[8])
        except ValueError:
            continue
        cases.append(Case("cfft_" + parts[0], "f32", (size,), median_us / 1000.0, checksum))
    return cases


def parse_fft_nd(text: str) -> list[Case]:
    """`transform,shape,iterations,samples,median_us,...,checksum` rows."""
    cases = []
    for line in text.splitlines():
        parts = line.strip().split(",")
        if len(parts) != 9 or parts[0] == "transform":
            continue
        try:
            shape = tuple(int(dimension) for dimension in parts[1].split("x"))
            median_us = float(parts[4])
            checksum = float(parts[8])
        except ValueError:
            continue
        dtype = "f32" if parts[0].endswith("_f32") else "f64"
        cases.append(Case(parts[0], dtype, shape, median_us / 1000.0, checksum))
    return cases


def parse_tanh_backward(text: str) -> list[Case]:
    """`elements=N median_ms=X checksum=Y` from the VTL and NumPy drivers."""
    cases = []
    for line in text.splitlines():
        elements = re.search(r"elements=(\d+)", line)
        median = re.search(rf"median_ms={NUM}", line)
        checksum = re.search(rf"checksum={NUM}", line)
        if elements and median and checksum:
            cases.append(
                Case(
                    "tanh_backward",
                    "f64",
                    (int(elements.group(1)),),
                    float(median.group(1)),
                    float(checksum.group(1)),
                )
            )
    return cases


def parse_unary_gates(text: str) -> list[Case]:
    """`op=NAME elements=N median_ms=X checksum=Y` from the VTL and NumPy drivers."""
    cases = []
    for line in text.splitlines():
        operation = re.search(r"op=(\w+)", line)
        elements = re.search(r"elements=(\d+)", line)
        median = re.search(rf"median_ms={NUM}", line)
        checksum = re.search(rf"checksum={NUM}", line)
        if operation and elements and median and checksum:
            cases.append(
                Case(
                    operation.group(1),
                    "f64",
                    (int(elements.group(1)),),
                    float(median.group(1)),
                    float(checksum.group(1)),
                )
            )
    return cases


def parse_pair(source: str) -> Callable[[str], list[Case]]:
    """`source | op | size | median_ms | stddev_ms | checksum` rows."""
    row = re.compile(
        rf"^{source}\s*\|\s*(\w+)\s*\|\s*([^|]+?)\s*\|\s*{NUM}\s*\|\s*{NUM}\s*\|\s*{NUM}\s*$"
    )

    def parse(text: str) -> list[Case]:
        cases = []
        for line in text.splitlines():
            match = row.match(line.strip())
            if not match:
                continue
            size = match.group(2)
            digits = tuple(int(d) for d in re.findall(r"\d+", size.split(" ")[0].split("-")[0])[:2])
            cases.append(
                Case(match.group(1), "f64", digits, float(match.group(3)), float(match.group(5)),
                     label=size, stddev_ms=float(match.group(4)))
            )
        return cases

    return parse


def gemm_from_pair(text: str) -> list[Case]:
    return [
        Case("gemm", "f64", (c.shape[0], c.shape[0]), c.ms, c.checksum, stddev_ms=c.stddev_ms)
        for c in parse_pair("vtl")(text)
        if c.operation == "gemm"
    ]


def gemm_numpy(text: str) -> list[Case]:
    row = re.compile(
        rf"^numpy gemm (\d+)x(\d+)\s*\|\s*{NUM} ms\s*\|\s*{NUM} GFLOPS\s*\|\s*{NUM}\s*$"
    )
    return [
        Case("gemm", "f64", (int(m.group(1)), int(m.group(2))), float(m.group(3)),
             float(m.group(5)))
        for m in (row.match(line.strip()) for line in text.splitlines())
        if m
    ]


def pair_vtl_without(operations: tuple[str, ...]) -> Callable[[str], list[Case]]:
    def parse(text: str) -> list[Case]:
        return [c for c in parse_pair("vtl")(text) if c.operation not in operations]

    return parse


# --------------------------------------------------------------------------
# Workload registry
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class RunSpec:
    """One executable: a V driver (compiled with -prod) or a Python script."""

    key: str
    kind: str  # "v" or "py"
    source: str
    flags: tuple[str, ...] = ()
    requires: tuple[str, ...] = ()
    args: tuple[str, ...] = ()
    env: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class Group:
    benchmark: str
    baseline: str  # "numpy" or "pytorch"
    vtl_run: str
    base_run: str
    parse_vtl: Callable[[str], list[Case]]
    parse_base: Callable[[str], list[Case]]
    rtol: float = 1e-8
    backend: str = "pure-v"
    note: str = ""
    # Statistical validation for distinct RNG streams: (expected_total, abs_tolerance).
    statistical: tuple[float, float] | None = None


def v(key: str, source: str, *flags: str, requires: tuple[str, ...] = (), env=()) -> RunSpec:
    return RunSpec(key, "v", source, tuple(flags), requires, env=tuple(env))


def py(key: str, source: str, *args: str, requires: tuple[str, ...] = ("numpy",)) -> RunSpec:
    return RunSpec(key, "py", source, requires=requires, args=tuple(args))


CBLAS = ("-d", "vsl_blas_cblas")
# Extra tests on top of the shared checksum rule: each hypergeometric draw has mean 25000 and
# standard deviation about 79; seven draws are summed, so 6 sigma is about 1250.
HYPERGEOMETRIC = (7 * 25_000.0, 1250.0)

RUNS: tuple[RunSpec, ...] = (
    v("v_pair_purev", "pytorch_pair_bench.v"),
    v("v_pair_cblas", "pytorch_pair_bench.v", *CBLAS, requires=("cblas",)),
    py("py_matmul", "numpy_matmul_baseline.py"),
    py("py_pytorch_pair", "pytorch_pair_baseline.py", "all", requires=("torch",)),
    v("v_stats", "stats_bench.v"),
    py("py_stats", "numpy_stats_baseline.py"),
    v("v_tanh", "tanh_bench.v"),
    py("py_tanh", "numpy_tanh_baseline.py"),
    v("v_variance", "variance_bench.v"),
    v("v_svd_purev", "svd_bench.v"),
    v("v_svd_lapacke", "svd_bench.v", "-d", "vsl_lapack_lapacke", requires=("lapacke",)),
    py("py_svd", "numpy_svd_baseline.py"),
    v("v_conv2d", "conv2d_bench.v"),
    py("py_conv2d", "numpy_conv2d_baseline.py"),
    v("v_cumulative", "cumulative_bench.v"),
    py("py_cumulative", "numpy_cumulative_baseline.py"),
    v("v_extrema", "extrema_bench.v"),
    py("py_extrema", "numpy_extrema_baseline.py"),
    v("v_promoted_remainder", "promoted_remainder_bench.v"),
    py("py_promoted_remainder", "numpy_promoted_remainder_baseline.py"),
    v("v_ptp", "ptp_bench.v"),
    py("py_ptp", "numpy_ptp_baseline.py"),
    v("v_putmask", "putmask_bench.v"),
    py("py_putmask", "numpy_putmask_baseline.py"),
    v("v_vector_norm", "vector_norm_bench.v"),
    py("py_vector_norm", "numpy_vector_norm_baseline.py"),
    v("v_quantile", "quantile_select_bench.v"),
    py("py_quantile", "numpy_quantile_baseline.py"),
    v("v_multi_dot", "multi_dot_bench.v"),
    py("py_multi_dot", "numpy_multi_dot_baseline.py"),
    v("v_histogram2d", "histogram2d_bench.v"),
    py("py_histogram2d", "numpy_histogram2d_baseline.py"),
    v("v_hypergeometric", "hypergeometric_bench.v"),
    py("py_hypergeometric", "numpy_hypergeometric_baseline.py"),
    v("v_fft", "fft_bench.v"),
    py("py_fft", "numpy_fft_baseline.py"),
    v("v_fft_complex_f32", "fft_complex_f32_bench.v"),
    py("py_fft_complex_f32", "numpy_fft_complex_f32_baseline.py"),
    v("v_bce", "bce_bench.v"),
    py("py_bce", "numpy_bce_baseline.py"),
    v("v_histogram2d_density", "histogram2d_density_bench.v"),
    py("py_histogram2d_density", "numpy_histogram2d_density_baseline.py"),
    v("v_fft_nd", "fft_nd_bench.v"),
    py("py_fft_nd", "numpy_fft_nd_baseline.py"),
    v("v_autograd_tanh_backward", "autograd_tanh_backward_bench.v"),
    py("py_autograd_tanh_backward", "numpy_autograd_tanh_backward_baseline.py"),
    v("v_autograd_unary_gates", "autograd_unary_gates_backward_bench.v"),
    py("py_autograd_unary_gates", "numpy_autograd_unary_gates_baseline.py"),
)

GROUPS: tuple[Group, ...] = (
    Group("cpu-gemm", "numpy", "v_pair_purev", "py_matmul", gemm_from_pair, gemm_numpy,
          rtol=1e-8, backend="pure-v",
          note="f64 128/256/512; VTL checksum comes from the matched pair driver"),
    Group("cpu-gemm", "numpy", "v_pair_cblas", "py_matmul", gemm_from_pair, gemm_numpy,
          rtol=1e-8, backend="cblas"),
    Group("contiguous-statistics", "numpy", "v_stats", "py_stats",
          parse_underscore("vtl", ("sum", "mean")), parse_underscore("numpy", ("sum", "mean")),
          rtol=1e-8),
    Group("contiguous-variance", "numpy", "v_variance", "py_stats",
          parse_variance_vtl, parse_underscore("numpy", ("variance",)),
          rtol=1e-4, note="NumPy driver prints checksums with 4 decimals"),
    Group("contiguous-tanh", "numpy", "v_tanh", "py_tanh", parse_underscore("vtl", ("tanh",)),
          parse_underscore("numpy", ("tanh",)), rtol=1e-4),
    Group("reduced-svd", "numpy", "v_svd_purev", "py_svd", parse_svd, parse_svd, rtol=1e-6,
          backend="pure-v"),
    Group("reduced-svd", "numpy", "v_svd_lapacke", "py_svd", parse_svd, parse_svd, rtol=1e-6,
          backend="lapacke"),
    Group("conv2d", "numpy", "v_conv2d", "py_conv2d", parse_conv2d_vtl, parse_conv2d_numpy,
          rtol=1e-6),
    Group("cumulative", "numpy", "v_cumulative", "py_cumulative", parse_inline("vtl"),
          parse_inline("numpy"), rtol=1e-9),
    Group("extrema", "numpy", "v_extrema", "py_extrema", parse_inline("vtl"),
          parse_inline("numpy"), rtol=0.0),
    Group("promoted-remainder", "numpy", "v_promoted_remainder", "py_promoted_remainder",
          parse_inline("vtl"), parse_inline("numpy"), rtol=0.0),
    Group("ptp", "numpy", "v_ptp", "py_ptp", parse_inline("vtl"), parse_inline("numpy"), rtol=0.0),
    Group("putmask", "numpy", "v_putmask", "py_putmask", parse_inline("vtl"),
          parse_inline("numpy"), rtol=1e-9),
    Group("vector-norm", "numpy", "v_vector_norm", "py_vector_norm", parse_vector_norm_vtl,
          parse_vector_norm_numpy, rtol=1e-9),
    Group("quantile", "numpy", "v_quantile", "py_quantile", parse_quantile("vtl_select"),
          parse_quantile("numpy"), rtol=1e-6),
    Group("multi-dot", "numpy", "v_multi_dot", "py_multi_dot", parse_multi_dot, parse_multi_dot,
          rtol=1e-9),
    Group("histogram2d", "numpy", "v_histogram2d", "py_histogram2d", parse_histogram2d,
          parse_histogram2d, rtol=0.0),
    Group("hypergeometric", "numpy", "v_hypergeometric", "py_hypergeometric",
          parse_hypergeometric_vtl, parse_hypergeometric_numpy, statistical=HYPERGEOMETRIC,
          note="VTL and NumPy use different RNG streams; checksums are validated statistically"),
    Group("fft-rfft", "numpy", "v_fft", "py_fft", parse_fft("f64", 0), parse_fft("f64", 0),
          rtol=1e-9, note="f64 real FFT, contiguous and strided"),
    Group("fft-rfft-f32", "numpy", "v_fft", "py_fft", parse_fft("f32", 1), parse_fft("f32", 1),
          rtol=1e-4),
    Group("fft-cfft-f32", "numpy", "v_fft_complex_f32", "py_fft_complex_f32", parse_cfft_f32,
          parse_cfft_f32, rtol=1e-4,
          note="complex64 FFT; NumPy promotes to complex128 for the baseline"),
    Group("bce-with-logits", "numpy", "v_bce", "py_bce", parse_bce, parse_bce, rtol=1e-9),
    Group("histogram2d-density", "numpy", "v_histogram2d_density", "py_histogram2d_density",
          parse_histogram2d_density, parse_histogram2d_density, rtol=1e-9),
    Group("fft-nd", "numpy", "v_fft_nd", "py_fft_nd", parse_fft_nd, parse_fft_nd, rtol=1e-4),
    Group("autograd-tanh-backward", "numpy", "v_autograd_tanh_backward",
          "py_autograd_tanh_backward", parse_tanh_backward, parse_tanh_backward, rtol=1e-9),
    Group("autograd-unary-gates", "numpy", "v_autograd_unary_gates", "py_autograd_unary_gates",
          parse_unary_gates, parse_unary_gates, rtol=1e-9),
    # Matched VTL / PyTorch pair (#771). The VTL side always runs; torch is capability-gated.
    Group("pytorch-pair", "pytorch", "v_pair_purev", "py_pytorch_pair",
          pair_vtl_without(()), parse_pair("pytorch"), rtol=1e-6, backend="pure-v",
          note="sum/mean/tanh/gemm plus mlp_train_step and dataload cases"),
    Group("pytorch-pair", "pytorch", "v_pair_cblas", "py_pytorch_pair",
          pair_vtl_without(()), parse_pair("pytorch"), rtol=1e-6, backend="cblas"),
)

# Backends that have drivers in this directory but are not part of the default matrix.
GPU_NOTES = (
    ("cuda", "cpu-gemm", "CUDA GEMM driver (matmul_bench.v -d cuda) is not wired into the "
     "matrix yet; tracked in #729"),
    ("vulkan", "cpu-gemm", "Vulkan GEMM driver (vulkan_matmul_bench.v) is not wired into the "
     "matrix yet; tracked in #729"),
)


# --------------------------------------------------------------------------
# Capability detection
# --------------------------------------------------------------------------


def _run_quiet(command: list[str], timeout: int = 60) -> tuple[int, str]:
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as error:
        return 127, str(error)
    return completed.returncode, (completed.stdout + completed.stderr).strip()


def detect_capabilities(python: str) -> dict[str, dict[str, object]]:
    caps: dict[str, dict[str, object]] = {}

    def python_module(name: str) -> dict[str, object]:
        import_code = f"import {name}; print(getattr({name}, '__version__', 'unknown'))"
        code, out = _run_quiet([python, "-I", "-c", import_code])
        isolated = True
        if code != 0:
            # `-I` hides user-site packages, so a local install would look
            # missing. Fall back to a plain probe (matching how drivers run)
            # and record the weaker isolation in the provenance.
            code, out = _run_quiet([python, "-c", import_code])
            isolated = False
        if code == 0:
            entry: dict[str, object] = {"available": True, "version": out.splitlines()[-1]}
            if not isolated:
                entry["isolation"] = "user-site fallback (not importable under python -I)"
            return entry
        return {"available": False, "reason": f"python module '{name}' is not importable"}

    caps["numpy"] = python_module("numpy")
    caps["torch"] = python_module("torch")
    caps["scipy"] = python_module("scipy")

    pkg = shutil.which("pkg-config")

    def pkg_config(name: str) -> bool:
        return pkg is not None and _run_quiet([pkg, "--exists", name])[0] == 0

    # The vsl CBLAS backend links `-lopenblas`; headers alone are not enough.
    ldconfig = _run_quiet(["ldconfig", "-p"])[1] if shutil.which("ldconfig") else ""
    openblas = pkg_config("openblas") or "libopenblas.so" in ldconfig
    caps["cblas"] = {"available": True, "library": "openblas"} if openblas else {
        "available": False, "reason": "libopenblas (linked by -d vsl_blas_cblas) not found"}
    lapacke = pkg_config("lapacke") or Path("/usr/include/lapacke.h").exists()
    caps["lapacke"] = {"available": lapacke} if lapacke else {
        "available": False, "reason": "lapacke headers/pkg-config entry not found"}

    nvidia = shutil.which("nvidia-smi")
    if nvidia and _run_quiet([nvidia, "-L"])[0] == 0:
        caps["cuda_device"] = {"available": True, "devices": _run_quiet([nvidia, "-L"])[1]}
    else:
        caps["cuda_device"] = {"available": False, "reason": "nvidia-smi reports no CUDA device"}
    return caps


def _compile_error(stderr: str) -> str:
    lines = [line.strip() for line in stderr.splitlines()]
    if "builder error:" in lines:
        tail = [l for l in lines[lines.index("builder error:") + 1:] if l and not l.startswith("=")]
        return " ".join(tail[:2])
    errors = [l for l in lines if re.search(r"\berror:", l)]
    return " / ".join(errors[:3]) or "unknown compiler failure"


# --------------------------------------------------------------------------
# Execution
# --------------------------------------------------------------------------


@dataclass
class RunResult:
    spec: RunSpec
    status: str  # "ok" | "skipped" | "failed"
    reason: str = ""
    outputs: list[str] = field(default_factory=list)


class Runner:
    def __init__(self, args: argparse.Namespace, caps: dict[str, dict[str, object]]):
        self.args = args
        self.caps = caps
        self.v_command = shlex.split(args.v_command)
        self.build_dir = Path(args.build_dir)
        self.results: dict[str, RunResult] = {}
        self.env = dict(os.environ)
        self.env.setdefault("VJOBS", str(args.threads))
        self.env["OPENBLAS_NUM_THREADS"] = str(args.threads)
        self.env["OMP_NUM_THREADS"] = str(args.threads)
        self.env.setdefault("MKL_NUM_THREADS", str(args.threads))

    def missing(self, spec: RunSpec) -> str | None:
        for requirement in spec.requires:
            info = self.caps.get(requirement, {})
            if not info.get("available"):
                return f"{requirement}: {info.get('reason', 'not available')}"
        return None

    def execute(self, spec: RunSpec) -> RunResult:
        if spec.key in self.results:
            return self.results[spec.key]
        reason = self.missing(spec)
        if reason is not None:
            result = RunResult(spec, "skipped", reason)
            self.results[spec.key] = result
            return result
        try:
            command = self.prepare(spec)
        except RuntimeError as error:
            result = RunResult(spec, "failed", str(error))
            self.results[spec.key] = result
            return result
        outputs: list[str] = []
        total = self.args.warmup_runs + self.args.reps
        for index in range(total):
            try:
                completed = subprocess.run(
                    command, capture_output=True, text=True, env=self.env,
                    timeout=self.args.run_timeout,
                )
            except (OSError, subprocess.TimeoutExpired) as error:
                result = RunResult(spec, "failed", f"run failed: {error}")
                self.results[spec.key] = result
                return result
            if completed.returncode != 0:
                tail = (completed.stderr or completed.stdout).strip().splitlines()[-3:]
                result = RunResult(spec, "failed", f"exit {completed.returncode}: {' / '.join(tail)}")
                self.results[spec.key] = result
                return result
            if index >= self.args.warmup_runs:
                outputs.append(completed.stdout)
        result = RunResult(spec, "ok", outputs=outputs)
        self.results[spec.key] = result
        return result

    def prepare(self, spec: RunSpec) -> list[str]:
        source = HERE / spec.source
        if spec.kind == "py":
            return [self.args.python, str(source), *spec.args]
        binary = self.build_dir / (spec.key + (".exe" if os.name == "nt" else ""))
        if self.args.reuse_binaries and binary.exists():
            return [str(binary)]
        self.build_dir.mkdir(parents=True, exist_ok=True)
        # -prod is mandatory: compilation never happens inside a timed region.
        command = [*self.v_command, "-no-parallel", "-cc", self.args.cc, "-prod", *spec.flags,
                   "-o", str(binary), str(source)]
        print(f"[build] {spec.key}: {' '.join(command)}", file=sys.stderr, flush=True)
        completed = subprocess.run(command, capture_output=True, text=True, env=self.env)
        if completed.returncode != 0 or not binary.exists():
            raise RuntimeError(
                f"V compile failed ({completed.returncode}): {_compile_error(completed.stderr)}")
        return [str(binary)]


# --------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------


def case_name(case: Case) -> str:
    if case.label and case.label.startswith(case.operation):
        return case.label
    size = "x".join(str(n) for n in case.shape)
    return " ".join(part for part in (case.operation, case.label or size) if part)


def aggregate(per_run: list[list[Case]]) -> dict[tuple, dict[str, object]]:
    """Merge the per-execution case lists into median / min / max statistics."""
    merged: dict[tuple, dict[str, object]] = {}
    order: list[tuple] = []
    for cases in per_run:
        seen = set()
        for case in cases:
            if case.key in seen:
                raise ValueError(f"duplicate case {case.key} within one run")
            seen.add(case.key)
            if case.key not in merged:
                merged[case.key] = {"case": case, "ms": [], "checksums": []}
                order.append(case.key)
            if not math.isfinite(case.ms) or case.ms <= 0.0:
                raise ValueError(f"non-positive or non-finite time for {case.key}: {case.ms}")
            merged[case.key]["ms"].append(case.ms)
            if case.checksum is not None:
                merged[case.key]["checksums"].append(case.checksum)
    reps = len(per_run)
    for key in order:
        if len(merged[key]["ms"]) != reps:
            raise ValueError(f"case {key} missing from some executions")
    return {key: merged[key] for key in order}


def stats_of(values: list[float]) -> dict[str, float]:
    median = statistics.median(values)
    return {
        "median_ms": median,
        "min_ms": min(values),
        "max_ms": max(values),
        "rel_spread": (max(values) - min(values)) / median if median > 0 else 0.0,
        "reps": len(values),
    }


def build_group(group: Group, runner: Runner) -> tuple[dict | None, list[dict]]:
    """Return (benchmark record or None, skipped records)."""
    skipped: list[dict] = []
    vtl_run = runner.execute(next(r for r in RUNS if r.key == group.vtl_run))
    base_run = runner.execute(next(r for r in RUNS if r.key == group.base_run))
    base = group.baseline

    if vtl_run.status != "ok":
        skipped.append({"benchmark": group.benchmark, "backend": group.backend, "side": "vtl",
                        "status": vtl_run.status if vtl_run.status == "skipped" else "failed",
                        "reason": vtl_run.reason})
        return None, skipped

    try:
        vtl_cases = aggregate([group.parse_vtl(text) for text in vtl_run.outputs])
    except ValueError as error:
        skipped.append({"benchmark": group.benchmark, "backend": group.backend, "side": "vtl",
                        "status": "failed", "reason": f"cannot parse VTL output: {error}"})
        return None, skipped
    if not vtl_cases:
        skipped.append({"benchmark": group.benchmark, "backend": group.backend, "side": "vtl",
                        "status": "failed", "reason": "VTL output contained no parseable cases"})
        return None, skipped

    base_cases: dict[tuple, dict[str, object]] = {}
    base_status = "ok"
    base_reason = ""
    if base_run.status != "ok":
        base_status = base_run.status
        base_reason = base_run.reason
        skipped.append({"benchmark": group.benchmark, "backend": group.backend, "side": base,
                        "status": base_status, "reason": base_reason,
                        "provenance": {k: runner.caps.get(k) for k in base_run.spec.requires}})
    else:
        try:
            base_cases = aggregate([group.parse_base(text) for text in base_run.outputs])
        except ValueError as error:
            base_status, base_reason = "failed", f"cannot parse {base} output: {error}"
            skipped.append({"benchmark": group.benchmark, "backend": group.backend, "side": base,
                            "status": "failed", "reason": base_reason})

    results = []
    for key, entry in vtl_cases.items():
        case: Case = entry["case"]
        vtl_stats = stats_of(entry["ms"])
        record: dict[str, object] = {
            "operation": case.operation,
            "dtype": case.dtype,
            "shape": list(case.shape),
            "case": case_name(case),
            "backend": group.backend,
            "vtl_median_ms": vtl_stats["median_ms"],
            "vtl_min_ms": vtl_stats["min_ms"],
            "vtl_max_ms": vtl_stats["max_ms"],
            "vtl_rel_spread": vtl_stats["rel_spread"],
            "reps": vtl_stats["reps"],
        }
        if case.stddev_ms is not None:
            record["vtl_inner_stddev_ms"] = case.stddev_ms
        vtl_checksum = entry["checksums"][0] if entry["checksums"] else None
        record["vtl_checksum"] = vtl_checksum
        base_entry = base_cases.get(key)
        if base_status != "ok":
            record["baseline_status"] = base_status
            record["correctness_status"] = "not_compared"
        elif base_entry is None:
            # VTL case without a NumPy/PyTorch counterpart (e.g. VTL-only cases).
            record["baseline_status"] = "no_matching_case"
            record["correctness_status"] = "not_compared"
        else:
            base_stats = stats_of(base_entry["ms"])
            record[f"{base}_median_ms"] = base_stats["median_ms"]
            record[f"{base}_min_ms"] = base_stats["min_ms"]
            record[f"{base}_max_ms"] = base_stats["max_ms"]
            record[f"{base}_rel_spread"] = base_stats["rel_spread"]
            record[f"{base}_over_vtl"] = base_stats["median_ms"] / vtl_stats["median_ms"]
            base_checksum = base_entry["checksums"][0] if base_entry["checksums"] else None
            record[f"{base}_checksum"] = base_checksum
            record["baseline_status"] = "ok"
            if group.statistical is not None and vtl_checksum is not None and base_checksum is not None:
                expected, tolerance = group.statistical
                ok = (abs(vtl_checksum - expected) <= tolerance
                      and abs(base_checksum - expected) <= tolerance)
                record["checksum_validation"] = "statistical"
                record["correctness_status"] = "pass" if ok else "fail"
            elif vtl_checksum is None or base_checksum is None:
                record["correctness_status"] = "unchecked"
            else:
                error = abs(vtl_checksum - base_checksum)
                record["checksum_abs_error"] = error
                record["checksum_validation"] = f"rtol={group.rtol:g}"
                ok = error <= group.rtol * max(1.0, abs(base_checksum))
                record["correctness_status"] = "pass" if ok else "fail"
        results.append(record)

    benchmark = {
        "benchmark": group.benchmark,
        "backend": group.backend,
        "baseline": base,
        "unit": "ms",
        "ratio_definition": f"{base}_over_vtl = {base} median time / VTL median time (measured, host-specific)",
        "note": group.note,
        "status": "ok" if base_status == "ok" else "partial",
        "results": results,
    }
    return benchmark, skipped


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------


def fmt_ms(record: dict, prefix: str) -> str:
    median = record.get(f"{prefix}_median_ms")
    if median is None:
        return "-"
    return f"{median:.4g} ({record[f'{prefix}_min_ms']:.3g}-{record[f'{prefix}_max_ms']:.3g})"


def markdown(payload: dict) -> str:
    env = payload["environment"]
    lines = [
        "# VTL benchmark matrix",
        "",
        f"- schema_version: {payload['schema_version']}; generated: {payload['generated_utc']}",
        f"- host: {env['os']} ({env['machine']}), logical CPUs {env['logical_cpu_count']}",
        f"- V: {env['v_version']}; C compiler: {env['c_compiler']}; NumPy: {env['numpy_version']}; "
        f"PyTorch: {env.get('torch_version') or 'not installed'}",
        f"- method: `-prod` build, {payload['method']['warmup_runs']} discarded + "
        f"{payload['method']['reps']} recorded executions per driver, threads={payload['method']['threads']}",
        "- cells show `median (min-max)` milliseconds across executions; "
        "`ratio` is baseline time / VTL time as measured (>1: the VTL run took less time on this host).",
        "",
        "| benchmark | backend | case | dtype | VTL ms | baseline | baseline ms | ratio | check |",
        "| --- | --- | --- | --- | ---: | --- | ---: | ---: | --- |",
    ]
    for bench in payload["benchmarks"]:
        base = bench["baseline"]
        for record in bench["results"]:
            ratio = record.get(f"{base}_over_vtl")
            lines.append(
                f"| {bench['benchmark']} | {bench['backend']} | {record['case']} "
                f"| {record['dtype']} | {fmt_ms(record, 'vtl')} | {base} | "
                f"{fmt_ms(record, base)} | {'-' if ratio is None else f'{ratio:.2f}'} | "
                f"{record['correctness_status']} |"
            )
    lines += ["", "## Skipped / failed records", ""]
    if payload["skipped"]:
        lines += ["| benchmark | backend | side | status | reason |", "| --- | --- | --- | --- | --- |"]
        for item in payload["skipped"]:
            reason = str(item["reason"]).replace("|", "/").replace("\n", " ")
            lines.append(f"| {item['benchmark']} | {item['backend']} | {item['side']} | "
                         f"{item['status']} | {reason} |")
    else:
        lines.append("None.")
    lines.append("")
    return "\n".join(lines)


def capture_environment(caps: dict, args: argparse.Namespace) -> dict:
    env = environment_metadata()

    def first_line(command: list[str]) -> str | None:
        code, out = _run_quiet(command)
        return out.splitlines()[0] if code == 0 and out else None

    env["v_version"] = env["v_version"] or first_line([*shlex.split(args.v_command), "version"])
    env["c_compiler"] = env["c_compiler"] or first_line([args.cc, "--version"])
    env["numpy_version"] = env["numpy_version"] or caps["numpy"].get("version")
    env["torch_version"] = caps["torch"].get("version")
    env["scipy_version"] = caps["scipy"].get("version")
    env["threads"] = args.threads
    env["capabilities"] = caps
    return env


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out-dir", default="benchmark-matrix", help="directory for JSON/Markdown")
    parser.add_argument("--build-dir", default=None, help="where -prod binaries go (default OUT/bin)")
    parser.add_argument("--v-command", default=os.environ.get("VTL_BENCH_V", "v"),
                        help="V launcher, e.g. 'v' or '~/.cache/vlanes/vrun v' (env VTL_BENCH_V)")
    parser.add_argument("--cc", default=os.environ.get("VTL_BENCH_CC", "gcc"))
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--reps", type=int, default=3, help="recorded executions per driver")
    parser.add_argument("--warmup-runs", type=int, default=1, help="discarded executions per driver")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--run-timeout", type=int, default=900)
    parser.add_argument("--only", default="", help="comma list of benchmark names to run")
    parser.add_argument("--reuse-binaries", action="store_true",
                        help="skip compilation when the -prod binary already exists (iteration only)")
    parser.add_argument("--quick", action="store_true", help="--reps 1 --warmup-runs 0")
    args = parser.parse_args(argv)
    if args.quick:
        args.reps, args.warmup_runs = 1, 0
    if args.reps < 1 or args.warmup_runs < 0:
        parser.error("--reps must be >= 1 and --warmup-runs >= 0")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    args.build_dir = args.build_dir or str(out_dir / "bin")
    args.v_command = os.path.expanduser(args.v_command)

    caps = detect_capabilities(args.python)
    if not caps["numpy"]["available"]:
        print("numpy is required for the matrix", file=sys.stderr)
        return 2
    runner = Runner(args, caps)
    wanted = {name for name in args.only.split(",") if name}
    benchmarks: list[dict] = []
    skipped: list[dict] = []
    for group in GROUPS:
        if wanted and group.benchmark not in wanted:
            continue
        print(f"[group] {group.benchmark} ({group.backend}) vs {group.baseline}", file=sys.stderr,
              flush=True)
        record, group_skips = build_group(group, runner)
        if record is not None:
            benchmarks.append(record)
        skipped.extend(group_skips)
    for backend, benchmark, reason in GPU_NOTES:
        if not wanted or benchmark in wanted:
            skipped.append({"benchmark": benchmark, "backend": backend, "side": "vtl",
                            "status": "skipped", "reason": reason,
                            "provenance": {"cuda_device": caps["cuda_device"]}})

    payload = {
        "schema_version": SCHEMA_VERSION,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "environment": capture_environment(caps, args),
        "method": {"warmup_runs": args.warmup_runs, "reps": args.reps, "threads": args.threads,
                   "build": "v -no-parallel -cc %s -prod (compiled before any timed execution)"
                            % args.cc},
        "benchmarks": benchmarks,
        "skipped": skipped,
    }
    (out_dir / "results.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    table = markdown(payload)
    (out_dir / "results.md").write_text(table, encoding="utf-8")
    print(table)
    failures = [r for b in benchmarks for r in b["results"] if r["correctness_status"] == "fail"]
    hard = [s for s in skipped if s["status"] == "failed"]
    if failures or hard:
        print(f"{len(failures)} checksum failures, {len(hard)} failed drivers", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
