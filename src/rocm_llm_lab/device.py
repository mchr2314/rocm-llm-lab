"""Accelerator detection.

Reports whether we are running on an AMD ROCm GPU, an NVIDIA CUDA GPU, or
CPU. Works with or without PyTorch installed; without torch it degrades to a
CPU report so the rest of the toolkit still runs.
"""

from __future__ import annotations

import platform
from dataclasses import dataclass, asdict
from typing import Optional


@dataclass
class DeviceInfo:
    """Description of the active compute device."""

    backend: str          # "rocm" | "cuda" | "cpu"
    name: str             # human-readable device name
    torch_available: bool
    torch_version: Optional[str] = None
    total_memory_gb: Optional[float] = None
    capability: Optional[str] = None  # e.g. "gfx90a" (ROCm) or "8.0" (CUDA)

    def to_dict(self) -> dict:
        return asdict(self)

    def summary(self) -> str:
        mem = f"{self.total_memory_gb:.1f} GB" if self.total_memory_gb else "unknown"
        cap = f" [{self.capability}]" if self.capability else ""
        return f"{self.backend.upper()}: {self.name}{cap} | memory={mem}"


def _torch():
    try:
        import torch  # noqa: WPS433 (runtime optional import)

        return torch
    except Exception:  # pragma: no cover - torch optional
        return None


def detect_device() -> DeviceInfo:
    """Detect the best available accelerator.

    AMD ROCm builds of PyTorch expose ``torch.version.hip``. We use that to
    distinguish ROCm from CUDA, since both report through ``torch.cuda``.
    """
    torch = _torch()
    if torch is None:
        return DeviceInfo(
            backend="cpu",
            name=f"{platform.processor() or platform.machine()} (CPU)",
            torch_available=False,
        )

    is_hip = bool(getattr(torch.version, "hip", None))

    if torch.cuda.is_available():
        idx = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        mem_gb = props.total_memory / (1024 ** 3)
        if is_hip:
            cap = getattr(props, "gcnArchName", None)
            backend = "rocm"
        else:
            cap = f"{props.major}.{props.minor}"
            backend = "cuda"
        return DeviceInfo(
            backend=backend,
            name=props.name,
            torch_available=True,
            torch_version=torch.__version__,
            total_memory_gb=round(mem_gb, 2),
            capability=cap,
        )

    return DeviceInfo(
        backend="cpu",
        name=f"{platform.processor() or platform.machine()} (CPU)",
        torch_available=True,
        torch_version=torch.__version__,
    )


def resolve_torch_device(info: Optional[DeviceInfo] = None):
    """Return a torch.device for the detected backend, or None if no torch."""
    torch = _torch()
    if torch is None:
        return None
    info = info or detect_device()
    if info.backend in ("rocm", "cuda"):
        return torch.device("cuda")  # ROCm also uses the "cuda" device string
    return torch.device("cpu")
