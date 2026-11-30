"""CPU precision oracle for l2_normalize; not an NPU implementation."""
import math

import torch


def l2_normalize(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    xf = x.float()
    # Qwen uses sum(x*x) + eps, not max(sum(x*x), eps).
    return (xf * torch.rsqrt((xf * xf).sum(dim=dim, keepdim=True) + eps)).to(x.dtype)
