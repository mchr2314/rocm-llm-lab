"""rocm-llm-lab: benchmark and LoRA fine-tuning toolkit for AMD ROCm GPUs."""

from .device import detect_device, DeviceInfo

__version__ = "0.1.0"
__all__ = ["detect_device", "DeviceInfo", "__version__"]
