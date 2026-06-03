"""Minimal LoRA fine-tuning demo (NumPy).

We train a tiny next-character language model and adapt its main projection
matrix with a LoRA decomposition (W + B@A, where A and B are low-rank). Only
the LoRA factors are trained; the base matrix is frozen. This mirrors how LoRA
is used on large models, but at a size that runs in milliseconds on CPU and
scales up cleanly on a ROCm/CUDA GPU.

The implementation is intentionally pure-NumPy: no downloads, deterministic
with a seed, and easy to read. Loss is cross-entropy on next-char prediction.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict, field
from typing import List, Optional

import numpy as np

from .data import CharDataset, default_dataset
from .device import detect_device


@dataclass
class FinetuneResult:
    backend: str
    steps: int
    rank: int
    batch_size: int
    learning_rate: float
    initial_loss: float
    final_loss: float
    trainable_params: int
    base_params: int
    seconds: float
    loss_curve: List[float] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    def summary(self) -> str:
        drop = self.initial_loss - self.final_loss
        ratio = self.trainable_params / max(self.base_params, 1)
        return (
            f"LoRA r={self.rank} on {self.backend}: "
            f"loss {self.initial_loss:.3f} -> {self.final_loss:.3f} "
            f"(-{drop:.3f}) in {self.steps} steps, "
            f"{self.trainable_params} trainable params "
            f"({ratio:.1%} of base) in {self.seconds:.3f}s"
        )


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


class LoRALanguageModel:
    """Embedding -> (frozen W + LoRA) -> logits over vocab.

    Shapes:
      embed:  (vocab, d)
      W:      (d, vocab)  frozen base projection
      A:      (rank, vocab)  trainable
      B:      (d, rank)      trainable, zero-init (so adapter starts as no-op)
    """

    def __init__(self, vocab: int, dim: int, rank: int, rng: np.random.Generator):
        self.vocab = vocab
        self.dim = dim
        self.rank = rank
        scale = 1.0 / np.sqrt(dim)
        self.embed = rng.normal(0, scale, size=(vocab, dim))
        self.W = rng.normal(0, scale, size=(dim, vocab))      # frozen
        self.A = rng.normal(0, scale, size=(rank, vocab))     # trainable
        self.B = np.zeros((dim, rank))                        # trainable
        self.alpha = 1.0

    @property
    def trainable_params(self) -> int:
        return self.A.size + self.B.size

    @property
    def base_params(self) -> int:
        return self.embed.size + self.W.size

    def effective_weight(self) -> np.ndarray:
        return self.W + self.alpha * (self.B @ self.A)

    def forward(self, x_ids: np.ndarray):
        """x_ids: (batch, block). Returns logits (batch, block, vocab) + cache."""
        h = self.embed[x_ids]                 # (batch, block, dim)
        weff = self.effective_weight()        # (dim, vocab)
        logits = h @ weff                     # (batch, block, vocab)
        return logits, h

    def loss_and_grads(self, x_ids: np.ndarray, y_ids: np.ndarray):
        batch, block = x_ids.shape
        logits, h = self.forward(x_ids)
        probs = _softmax(logits)              # (batch, block, vocab)

        # cross-entropy
        n = batch * block
        flat_probs = probs.reshape(n, self.vocab)
        flat_y = y_ids.reshape(n)
        logp = np.log(flat_probs[np.arange(n), flat_y] + 1e-12)
        loss = float(-logp.mean())

        # dL/dlogits
        dlogits = probs.reshape(n, self.vocab).copy()
        dlogits[np.arange(n), flat_y] -= 1.0
        dlogits /= n
        dlogits = dlogits.reshape(batch, block, self.vocab)

        # grads only for LoRA factors (W and embed frozen)
        h_flat = h.reshape(n, self.dim)               # (n, dim)
        dlogits_flat = dlogits.reshape(n, self.vocab)  # (n, vocab)
        # effective_weight = W + alpha * B @ A
        # dW_eff = h^T @ dlogits  -> (dim, vocab)
        dWeff = h_flat.T @ dlogits_flat
        # dA = alpha * B^T @ dWeff ; dB = alpha * dWeff @ A^T
        dA = self.alpha * (self.B.T @ dWeff)
        dB = self.alpha * (dWeff @ self.A.T)
        return loss, dA, dB

    def step(self, dA: np.ndarray, dB: np.ndarray, lr: float) -> None:
        self.A -= lr * dA
        self.B -= lr * dB


def run_finetune(
    steps: int = 200,
    rank: int = 8,
    dim: int = 32,
    batch_size: int = 16,
    learning_rate: float = 0.5,
    block_size: int = 16,
    seed: int = 0,
    dataset: Optional[CharDataset] = None,
) -> FinetuneResult:
    """Train the LoRA adapter and report loss reduction.

    Pure NumPy so it runs without a GPU. On a ROCm/CUDA box the same loop
    structure ports directly to torch tensors for real model sizes.
    """
    if steps <= 0:
        raise ValueError("steps must be positive")
    if rank <= 0:
        raise ValueError("rank must be positive")

    import time

    rng = np.random.default_rng(seed)
    ds = dataset or default_dataset(block_size=block_size)
    model = LoRALanguageModel(ds.vocab_size, dim, rank, rng)

    info = detect_device()
    curve: List[float] = []
    initial_loss = None

    start = time.perf_counter()
    for _ in range(steps):
        xb, yb = ds.batch(batch_size, rng)
        loss, dA, dB = model.loss_and_grads(xb, yb)
        if initial_loss is None:
            initial_loss = loss
        model.step(dA, dB, learning_rate)
        curve.append(round(loss, 5))
    elapsed = time.perf_counter() - start

    final_loss = curve[-1] if curve else float("nan")

    return FinetuneResult(
        backend=info.backend,
        steps=steps,
        rank=rank,
        batch_size=batch_size,
        learning_rate=learning_rate,
        initial_loss=round(float(initial_loss), 5),
        final_loss=round(float(final_loss), 5),
        trainable_params=model.trainable_params,
        base_params=model.base_params,
        seconds=round(elapsed, 4),
        loss_curve=curve,
    )
