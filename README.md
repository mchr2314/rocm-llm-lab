# rocm-llm-lab

A small, honest benchmarking and LoRA fine-tuning toolkit for evaluating
**AMD ROCm GPUs** against CUDA/CPU baselines.

The goal of this project is practical: give developers a single command to
(1) detect their accelerator, (2) measure raw matmul / memory-bandwidth
throughput, and (3) run a short LoRA fine-tune so they can compare wall-clock
training time across hardware. It is built to run on CPU for development and
on GPU (ROCm or CUDA) for real workloads.

## Why this needs a GPU

LoRA fine-tuning and throughput benchmarking are compute-bound. On CPU the
benchmark and fine-tune commands run, but at toy sizes. To get meaningful
numbers — and to validate that the same code path works on AMD's ROCm stack —
you need an actual AMD GPU (e.g. MI210/MI300 class on AMD Developer Cloud).

## Features

- **Device detection** — reports CUDA, ROCm (HIP), or CPU, with memory + name.
- **Throughput benchmark** — FP32/FP16 matmul TFLOP/s and a memory-bandwidth
  probe, with a NumPy fallback when PyTorch is absent.
- **LoRA fine-tune** — minimal LoRA implementation over a tiny char-level model
  so the training loop is easy to read and runs anywhere.
- **JSON reports** — every run writes a machine-readable report for CI diffing.
- **Tested + CI** — pytest suite runs on CPU in GitHub Actions.

## Install

```bash
git clone https://github.com/<you>/rocm-llm-lab.git
cd rocm-llm-lab
pip install -e .
```

PyTorch is optional. For GPU runs install the matching build:

```bash
# AMD ROCm
pip install torch --index-url https://download.pytorch.org/whl/rocm6.2
# NVIDIA CUDA
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

## Usage

```bash
# 1. What am I running on?
rocm-llm-lab device

# 2. How fast is it?
rocm-llm-lab bench --dtype fp32 --size 2048 --iters 20

# 3. Train a tiny LoRA model and time it
rocm-llm-lab finetune --steps 200 --rank 8 --report runs/finetune.json
```

All commands accept `--report <path>` to dump JSON.

## Project layout

```
src/rocm_llm_lab/
  device.py     device detection (cuda / rocm / cpu)
  benchmark.py  matmul TFLOP/s + bandwidth probe
  data.py       tiny char-level dataset
  finetune.py   minimal LoRA training loop
  cli.py        command-line entry point
tests/          pytest suite (CPU-only, no GPU required)
```

## License

MIT — see [LICENSE](LICENSE).
