from __future__ import annotations

import torch


def choose_device(name: str) -> torch.device:
    mps_available = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if mps_available:
            return torch.device("mps")
        return torch.device("cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but PyTorch cannot see a CUDA device.")
    if name == "mps" and not mps_available:
        raise RuntimeError("MPS was requested, but PyTorch cannot see an Apple GPU device.")
    return torch.device(name)
