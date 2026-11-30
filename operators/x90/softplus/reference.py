"""CPU precision oracle for softplus; not an NPU implementation."""
import math

import torch


def softplus(x: torch.Tensor, beta: float = 1.0, threshold: float = 20.0) -> torch.Tensor:
    if not math.isfinite(beta) or beta <= 0 or not math.isfinite(threshold):
        raise ValueError("The X90 candidate requires finite beta > 0 and threshold")
    z = x.float() * beta
    stable = (torch.clamp_min(z, 0) + torch.log1p(torch.exp(-torch.abs(z)))) / beta
    return torch.where(z > threshold, x.float(), stable).to(x.dtype)
