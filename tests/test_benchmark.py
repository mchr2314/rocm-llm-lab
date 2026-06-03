import math

from rocm_llm_lab.benchmark import run_benchmark, BenchResult


def test_benchmark_runs_small():
    r = run_benchmark(dtype="fp32", size=64, iters=2)
    assert isinstance(r, BenchResult)
    assert r.size == 64
    assert r.iters == 2
    assert r.matmul_tflops > 0
    assert r.bandwidth_gbps > 0
    assert math.isfinite(r.matmul_tflops)


def test_benchmark_rejects_bad_args():
    import pytest

    with pytest.raises(ValueError):
        run_benchmark(size=0)
    with pytest.raises(ValueError):
        run_benchmark(iters=0)


def test_benchmark_engine_is_known():
    r = run_benchmark(size=32, iters=1)
    assert r.engine in ("torch", "numpy")
    assert r.backend in ("rocm", "cuda", "cpu")
