#!/usr/bin/env python3
"""NumPy baseline matching the end-to-end VTL contiguous tanh benchmark."""

import time

import numpy as np


def bench_tanh() -> None:
    for n in (100_000, 1_000_000):
        values = (np.arange(n, dtype=np.float64) % 1000 + 1) / 1000.0
        for _ in range(3):
            np.tanh(values)
        samples = []
        checksum = 0.0
        for _ in range(10):
            started = time.perf_counter_ns()
            result = np.tanh(values)
            samples.append((time.perf_counter_ns() - started) / 1_000_000)
            checksum = float(np.sum(result))
        mean_ms = sum(samples) / len(samples)
        print(f"numpy_tanh | {n} | {mean_ms:.4f} | checksum={checksum:.6f}")


if __name__ == "__main__":
    bench_tanh()
