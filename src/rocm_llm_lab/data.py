"""A tiny char-level dataset for the demo LoRA fine-tune.

Deliberately minimal: we encode a short corpus into integer token ids and
serve fixed-length (input, target) windows for next-character prediction.
This keeps the training loop self-contained and runnable anywhere, with no
downloads required.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

# Short corpus describing the project domain. Content is arbitrary; what
# matters is that the model has a stable next-char signal to learn.
DEFAULT_CORPUS = (
    "amd rocm gpus accelerate deep learning. "
    "lora fine-tuning adapts large models with few parameters. "
    "benchmarks measure throughput in teraflops and bandwidth in gigabytes. "
    "the lab compares cpu, cuda, and rocm backends fairly. "
)


@dataclass
class CharDataset:
    """Char-level dataset with a fixed context window."""

    text: str
    block_size: int = 16

    def __post_init__(self) -> None:
        if self.block_size <= 0:
            raise ValueError("block_size must be positive")
        chars = sorted(set(self.text))
        if len(chars) < 2:
            raise ValueError("corpus must contain at least 2 distinct chars")
        self.stoi = {c: i for i, c in enumerate(chars)}
        self.itos = {i: c for c, i in self.stoi.items()}
        self.vocab_size = len(chars)
        self.data = np.array([self.stoi[c] for c in self.text], dtype=np.int64)
        if len(self.data) <= self.block_size:
            raise ValueError("corpus too short for the requested block_size")

    def __len__(self) -> int:
        return len(self.data) - self.block_size

    def get(self, idx: int) -> Tuple[np.ndarray, np.ndarray]:
        """Return (input_ids, target_ids), each of length block_size."""
        if idx < 0 or idx >= len(self):
            raise IndexError(idx)
        x = self.data[idx : idx + self.block_size]
        y = self.data[idx + 1 : idx + 1 + self.block_size]
        return x, y

    def batch(self, batch_size: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
        """Sample a random batch of (inputs, targets)."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        idxs = rng.integers(0, len(self), size=batch_size)
        xs: List[np.ndarray] = []
        ys: List[np.ndarray] = []
        for i in idxs:
            x, y = self.get(int(i))
            xs.append(x)
            ys.append(y)
        return np.stack(xs), np.stack(ys)


def default_dataset(block_size: int = 16) -> CharDataset:
    return CharDataset(DEFAULT_CORPUS, block_size=block_size)
