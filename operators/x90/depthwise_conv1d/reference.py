"""CPU precision oracle for depthwise_conv1d; not an NPU implementation."""
import torch
import torch.nn.functional as F


def depthwise_conv1d_k4(x: torch.Tensor, weight: torch.Tensor,
                       bias: torch.Tensor | None = None, padding: int = 0) -> torch.Tensor:
    if x.ndim != 3 or weight.shape != (x.shape[1], 1, 4) or padding not in (0, 3):
        raise ValueError("Expected [B,C,L], [C,1,4], padding 0 or 3")
    if bias is not None and bias.shape != (x.shape[1],):
        raise ValueError("Expected bias[C]")
    padded = F.pad(x.float(), (padding, padding))
    length = padded.shape[-1] - 3
    if length <= 0:
        raise ValueError("Input shorter than the kernel")
    terms = [padded[:, :, i:i + length] * weight[:, 0, i].float()[None, :, None]
             for i in range(4)]
    result = terms[0] + terms[1] + terms[2] + terms[3]
    if bias is not None:
        result = result + bias.float()[None, :, None]
    return result.to(x.dtype)
