"""Optional CUDA allocator budget shared by training and serving commands."""

import math


def configure_gpu_memory(gpu_memory_gb=None):
    """Reserve 0.3 decimal GB of the requested budget for CUDA overhead.

    With no explicit budget, leave device selection and memory allocation alone.
    The allocator cap does not limit CUDA overhead or other applications.
    """
    if gpu_memory_gb is None:
        return
    budget = float(gpu_memory_gb)
    if not math.isfinite(budget) or budget <= 0.3:
        raise ValueError("GPU memory budget must be finite and greater than 0.3 GB")

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("--gpu-memory-gb requires an NVIDIA CUDA device; omit it for CPU training")
    limits = []
    for device in range(torch.cuda.device_count()):
        total = torch.cuda.get_device_properties(device).total_memory
        if budget * 1e9 > total:
            raise ValueError(f"GPU memory budget exceeds device {device}'s physical memory")
        limits.append((device, (budget - 0.3) * 1e9 / total))
    for device, fraction in limits:
        torch.cuda.set_per_process_memory_fraction(fraction, device=device)
