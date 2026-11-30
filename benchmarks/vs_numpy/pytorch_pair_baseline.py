#!/usr/bin/env python3
"""PyTorch baselines matched to pytorch_pair_bench.v.

The workloads, dtypes, warmup, repetitions, and checksums mirror the VTL
benchmark so the two sets of rows can be paired directly.
"""

import os
import statistics
import sys
import time

try:
    import torch
except ImportError:
    print("PyTorch not installed - skip", file=sys.stderr)
    sys.exit(0)

WARMUP = 3
ITERATIONS = 10


def time_op(operation):
    """Return (samples_ms, last_result); sync device work before recording."""
    samples = []
    result = None
    for _ in range(ITERATIONS):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter_ns()
        result = operation()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        samples.append((time.perf_counter_ns() - started) / 1_000_000)
    return samples, result


def report(op, size, samples, checksum):
    median = statistics.median(samples)
    spread = statistics.stdev(samples) if len(samples) > 1 else 0.0
    print(f"pytorch | {op} | {size} | {median:.4f} | {spread:.4f} | {checksum:.6f}")


def vector(n):
    return (torch.arange(n, device=device, dtype=torch.float64) % 1000 + 1) / 1000.0


def bench_stat(op, n):
    values = vector(n)

    def operation():
        return torch.sum(values) if op == "sum" else torch.mean(values)

    for _ in range(WARMUP):
        operation()
    samples, _ = time_op(operation)
    checksum = 0.0
    for _ in range(ITERATIONS):
        checksum += float(operation())
    report(op, n, samples, checksum)


def bench_tanh(n):
    values = vector(n)

    def operation():
        return torch.tanh(values)

    for _ in range(WARMUP):
        operation()
    samples, _ = time_op(operation)
    checksum = 0.0
    for _ in range(ITERATIONS):
        checksum += float(operation()[n // 2])
    report("tanh", n, samples, checksum)


def bench_gemm(n):
    i = torch.arange(n, device=device).view(n, 1)
    j = torch.arange(n, device=device).view(1, n)
    a = (((i * 17 + j * 13) % 997) + 1).double() / 997.0
    b = (((i * 7 + j * 19) % 991) + 1).double() / 991.0

    def operation():
        return a @ b

    for _ in range(WARMUP):
        operation()
    samples, _ = time_op(operation)
    checksum = 0.0
    for _ in range(ITERATIONS):
        checksum += float(operation()[n // 2, n // 2])
    report("gemm", f"{n}x{n}", samples, checksum)


MLP_DIMS = (128, 64, 64, 32)


def mlp_weight(out, inp):
    o = torch.arange(out, device=device).view(out, 1)
    i = torch.arange(inp, device=device).view(1, inp)
    return ((((o * 13 + i * 7) % 101) - 50).double() / 500.0).requires_grad_(True)


def mlp_bias(out):
    o = torch.arange(out, device=device)
    return ((((o % 7) - 3).double()) / 100.0).view(1, out).clone().requires_grad_(True)


def bench_train_step(batch):
    """Forward + MSE loss + backward of a 128-64-64-32 ReLU MLP (no optimizer)."""
    params = []
    for idx in range(3):
        params.append((mlp_weight(MLP_DIMS[idx + 1], MLP_DIMS[idx]), mlp_bias(MLP_DIMS[idx + 1])))
    b = torch.arange(batch, device=device).view(batch, 1)
    x = (((b * 3 + torch.arange(MLP_DIMS[0], device=device).view(1, -1) * 5) % 17).double() / 17.0)
    y = (((b + torch.arange(MLP_DIMS[3], device=device).view(1, -1)) % 5).double() / 5.0)

    def step():
        for weight, bias in params:
            weight.grad = None
            bias.grad = None
        hidden = x
        for idx, (weight, bias) in enumerate(params):
            hidden = hidden @ weight.t() + bias
            if idx < 2:
                hidden = torch.relu(hidden)
        loss = torch.mean((hidden - y) ** 2)
        loss.backward()
        return float(loss.detach())

    loss_value = 0.0
    for _ in range(WARMUP):
        loss_value = step()
    samples, _ = time_op(step)
    loss_value = step()
    # Same checksum as the VTL side: loss + sum(dW1) + sum(db3).
    checksum = loss_value + float(params[0][0].grad.sum()) + float(params[2][1].grad.sum())
    report("mlp_train_step", f"{batch}x128-64-64-32", samples, checksum)


DL_SAMPLES, DL_FEATURES, DL_BATCH = 16384, 64, 256


def bench_dataload(permuted):
    """One epoch of batch production; checksum computed outside the timed region."""
    i = torch.arange(DL_SAMPLES, device=device).view(-1, 1)
    k = torch.arange(DL_FEATURES, device=device).view(1, -1)
    data = (((i * 31 + k * 17) % 1009).double() / 1009.0).contiguous()
    order = (torch.arange(DL_SAMPLES, device=device) * 7919) % DL_SAMPLES
    batches = DL_SAMPLES // DL_BATCH

    def epoch():
        out = []
        for b in range(batches):
            lo = b * DL_BATCH
            if permuted:
                out.append(data[order[lo:lo + DL_BATCH]])
            else:
                out.append(data[lo:lo + DL_BATCH])
        return out

    for _ in range(WARMUP):
        epoch()
    samples, _ = time_op(epoch)
    checksum = 0.0
    for batch in epoch():
        flat = batch.reshape(-1)
        checksum += float(flat[0]) + float(flat[-1])
    name = "dataload_permuted" if permuted else "dataload_sequential"
    report(name, f"{DL_SAMPLES}x{DL_FEATURES} b{DL_BATCH}", samples, checksum)


def main():
    global device
    name = os.getenv("PYTORCH_BENCH_DEVICE", "cpu")
    if name.startswith("cuda") and torch.cuda.is_available():
        device = torch.device(name)
    else:
        device = torch.device("cpu")
    torch.set_num_threads(2)
    print(
        f"pytorch | version={torch.__version__} | device={device.type} "
        f"| dtype=float64 | threads={torch.get_num_threads()} "
        f"| MKL={torch.backends.mkl.is_available()} "
        f"| oneDNN={torch.backends.mkldnn.is_available() and torch.backends.mkldnn.enabled} "
        f"| warmup={WARMUP} | iterations={ITERATIONS}"
    )
    command = sys.argv[1] if len(sys.argv) > 1 else "all"
    workloads = {
        "sum": lambda: [bench_stat("sum", n) for n in (100_000, 1_000_000)],
        "mean": lambda: [bench_stat("mean", n) for n in (100_000, 1_000_000)],
        "tanh": lambda: [bench_tanh(n) for n in (100_000, 1_000_000)],
        "gemm": lambda: [bench_gemm(n) for n in (128, 256, 512)],
        "train_step": lambda: [bench_train_step(n) for n in (32, 64)],
        "dataload": lambda: [bench_dataload(False), bench_dataload(True)],
    }
    if command == "all":
        for run in workloads.values():
            run()
    elif command in workloads:
        workloads[command]()
    else:
        print(f"unknown: {command}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
