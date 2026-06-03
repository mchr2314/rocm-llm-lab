"""Throughput benchmarking: matmul TFLOP/s and memory bandwidth.

Prefers PyTorch (so it exercises the same kernels used for training on
ROCm/CUDA), and falls back to NumPy when torch is unavailable so the command
always returns numbers.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np

from .device import detect_device, resolve_torch_device


@dataclass
class BenchResult:
    backend: str
    engine: str          # "torch" | "numpy"
    dtype: str
    size: int
    iters: int
    matmul_tflops: float
    bandwidth_gbps: float
    seconds: float

    def to_dict(self) -> dict:
        return asdict(self)

    def summary(self) -> str:
        return (
            f"{self.engine}/{self.backend} {self.dtype} N={self.size}: "
            f"{self.matmul_tflops:.2f} TFLOP/s, "
            f"{self.bandwidth_gbps:.1f} GB/s "
            f"({self.seconds:.3f}s)"
        )


def _matmul_flops(n: int, iters: int) -> float:
    """FLOPs for `iters` multiplications of two NxN matrices.

    A single NxN @ NxN matmul costs 2*N^3 floating point operations.
    """
    return 2.0 * (n ** 3) * iters


def _bench_torch(dtype: str, size: int, iters: int) -> Optional[BenchResult]:
    try:
        import torch
    except Exception:
        return None

    info = detect_device()
    device = resolve_torch_device(info)
    tdtype = {"fp32": torch.float32, "fp16": torch.float16}.get(dtype, torch.float32)

    # fp16 on CPU is slow/unsupported for matmul; fall back to fp32 there.
    if device.type == "cpu" and tdtype == torch.float16:
        tdtype = torch.float32
        dtype = "fp32"

    a = torch.randn(size, size, device=device, dtype=tdtype)
    b = torch.randn(size, size, device=device, dtype=tdtype)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    # warmup
    for _ in range(2):
        _ = a @ b
    sync()

    start = time.perf_counter()
    for _ in range(iters):
        c = a @ b
    sync()
    elapsed = time.perf_counter() - start

    tflops = _matmul_flops(size, iters) / elapsed / 1e12

    # bandwidth probe: large elementwise add reads 2 arrays, writes 1
    bw_n = size * size
    x = torch.randn(bw_n, device=device, dtype=torch.float32)
    y = torch.randn(bw_n, device=device, dtype=torch.float32)
    sync()
    bstart = time.perf_counter()
    for _ in range(iters):
        z = x + y
    sync()
    belapsed = time.perf_counter() - bstart
    bytes_moved = 3 * bw_n * 4 * iters  # 3 arrays * 4 bytes (fp32)
    gbps = bytes_moved / belapsed / 1e9

    return BenchResult(
        backend=info.backend,
        engine="torch",
        dtype=dtype,
        size=size,
        iters=iters,
        matmul_tflops=round(tflops, 4),
        bandwidth_gbps=round(gbps, 2),
        seconds=round(elapsed, 4),
    )


def _bench_numpy(dtype: str, size: int, iters: int) -> BenchResult:
    npdtype = {"fp32": np.float32, "fp16": np.float16}.get(dtype, np.float32)
    a = np.random.randn(size, size).astype(npdtype)
    b = np.random.randn(size, size).astype(npdtype)

    _ = a @ b  # warmup

    start = time.perf_counter()
    for _ in range(iters):
        c = a @ b
    elapsed = time.perf_counter() - start
    tflops = _matmul_flops(size, iters) / elapsed / 1e12

    bw_n = size * size
    x = np.random.randn(bw_n).astype(np.float32)
    y = np.random.randn(bw_n).astype(np.float32)
    bstart = time.perf_counter()
    for _ in range(iters):
        z = x + y
    belapsed = time.perf_counter() - bstart
    bytes_moved = 3 * bw_n * 4 * iters
    gbps = bytes_moved / belapsed / 1e9

    return BenchResult(
        backend="cpu",
        engine="numpy",
        dtype=dtype,
        size=size,
        iters=iters,
        matmul_tflops=round(tflops, 4),
        bandwidth_gbps=round(gbps, 2),
        seconds=round(elapsed, 4),
    )


def run_benchmark(dtype: str = "fp32", size: int = 1024, iters: int = 10) -> BenchResult:
    """Run the throughput benchmark, preferring torch and falling back to numpy."""
    if size <= 0:
        raise ValueError("size must be positive")
    if iters <= 0:
        raise ValueError("iters must be positive")

    result = _bench_torch(dtype, size, iters)
    if result is not None:
        return result
    return _bench_numpy(dtype, size, iters)
