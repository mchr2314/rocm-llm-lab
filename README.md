# rocm-llm-lab

Open-source CLI for measuring matrix-multiplication throughput, memory bandwidth, and small LoRA fine-tuning timings across AMD ROCm GPUs, NVIDIA CUDA GPUs, and CPU baselines. Maintained by [Nomica Studio](https://inces.biz.id).

Documentation: [inces.biz.id/docs#rocm-llm-lab](https://inces.biz.id/docs#rocm-llm-lab)

## What it does

- Detects the active compute device (`rocm`, `cuda`, or `cpu`) along with device name and memory.
- Benchmarks FP32 and FP16 matrix multiplication (TFLOP/s) plus a memory-bandwidth copy probe, falling back to NumPy when PyTorch is not installed.
- Runs a minimal LoRA fine-tuning loop on a compact character-level model so training wall-clock time and loss curves can be compared across machines.
- Writes structured JSON reports via `--report <path>` for CI diffs and regression tracking.

## Hardware notes

All commands and tests run on CPU out of the box, which makes the package easy to validate in local shells and CPU-only CI runners. Because CPU matrix sizes are small, actual accelerator comparisons require a machine with an AMD ROCm or NVIDIA CUDA GPU and the matching PyTorch wheel installed.

## Install

```bash
git clone https://github.com/mchr2314/rocm-llm-lab.git
cd rocm-llm-lab
pip install -e .
```

PyTorch is optional. For GPU runs, install the build matching your driver stack:

```bash
# AMD ROCm
pip install torch --index-url https://download.pytorch.org/whl/rocm6.2

# NVIDIA CUDA
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

## Usage

```bash
# Detect the active accelerator
rocm-llm-lab device

# Measure FP32 matmul throughput and memory bandwidth
rocm-llm-lab bench --dtype fp32 --size 2048 --iters 20

# Run a short LoRA fine-tune and save metrics as JSON
rocm-llm-lab finetune --steps 200 --rank 8 --report runs/finetune.json
```

Every subcommand accepts `--report <path>` to save its output as JSON.

## Project layout

```text
src/rocm_llm_lab/
  device.py     device detection (rocm / cuda / cpu)
  benchmark.py  matmul TFLOP/s and memory-bandwidth probe
  data.py       character-level training dataset
  finetune.py   minimal LoRA training loop
  cli.py        command-line entry point
tests/          pytest suite (runs on CPU with no GPU required)
```

## Running tests

```bash
pip install -e ".[dev]"
pytest -q
```

## License

MIT — see [LICENSE](LICENSE).
