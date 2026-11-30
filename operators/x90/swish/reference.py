"""CPU precision oracle for swish; not an NPU implementation."""
import torch


def swish(x: torch.Tensor) -> torch.Tensor:
    return (x.float() * torch.sigmoid(x.float())).to(x.dtype)
