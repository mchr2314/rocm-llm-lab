"""Command-line interface for rocm-llm-lab."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

from . import __version__
from .device import detect_device
from .benchmark import run_benchmark
from .finetune import run_finetune


def _write_report(report_path: Optional[str], payload: dict) -> None:
    if not report_path:
        return
    path = Path(report_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))
    print(f"  report written: {path}")


def cmd_device(args: argparse.Namespace) -> int:
    info = detect_device()
    print(info.summary())
    _write_report(args.report, info.to_dict())
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    result = run_benchmark(dtype=args.dtype, size=args.size, iters=args.iters)
    print(result.summary())
    _write_report(args.report, result.to_dict())
    return 0


def cmd_finetune(args: argparse.Namespace) -> int:
    result = run_finetune(
        steps=args.steps,
        rank=args.rank,
        dim=args.dim,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        block_size=args.block_size,
        seed=args.seed,
    )
    print(result.summary())
    payload = result.to_dict()
    if not args.full_curve:
        # keep report compact by default
        payload["loss_curve"] = payload["loss_curve"][:: max(1, len(payload["loss_curve"]) // 20)]
    _write_report(args.report, payload)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="rocm-llm-lab",
        description="Benchmark and LoRA fine-tuning toolkit for AMD ROCm GPUs (CPU fallback).",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    d = sub.add_parser("device", help="detect and describe the active accelerator")
    d.add_argument("--report", help="write JSON report to this path")
    d.set_defaults(func=cmd_device)

    b = sub.add_parser("bench", help="run matmul + bandwidth throughput benchmark")
    b.add_argument("--dtype", choices=["fp32", "fp16"], default="fp32")
    b.add_argument("--size", type=int, default=1024, help="matrix dimension N")
    b.add_argument("--iters", type=int, default=10)
    b.add_argument("--report", help="write JSON report to this path")
    b.set_defaults(func=cmd_bench)

    f = sub.add_parser("finetune", help="run a tiny LoRA fine-tune and time it")
    f.add_argument("--steps", type=int, default=200)
    f.add_argument("--rank", type=int, default=8)
    f.add_argument("--dim", type=int, default=32)
    f.add_argument("--batch-size", type=int, default=16)
    f.add_argument("--lr", type=float, default=0.5)
    f.add_argument("--block-size", type=int, default=16)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--full-curve", action="store_true", help="store every loss point in report")
    f.add_argument("--report", help="write JSON report to this path")
    f.set_defaults(func=cmd_finetune)

    return p


def main(argv: Optional[list] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, IndexError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
