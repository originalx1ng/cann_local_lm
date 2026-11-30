"""CPU oracle for exported THD / state[B,H,Dv,Dk] ABI.

Compute in FP32; round state to its input dtype once per invocation.
Continuous FP16 decode must compare with an oracle rounded after each step.
"""
import math

import torch


def gated_delta_rule(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *,
                     beta: torch.Tensor, g: torch.Tensor, initial_state: torch.Tensor,
                     scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-batch oracle, no internal L2 normalization, explicit scale exactly once."""
    if query.ndim != 3 or key.shape != query.shape or value.ndim != 3:
        raise ValueError("Expected THD query/key/value")
    tokens, heads, dk = query.shape
    if tokens < 1 or value.shape[:2] != (tokens, heads):
        raise ValueError("Expected nonempty, equal token and head dimensions")
    if beta.shape != (tokens, heads) or g.shape != (tokens, heads):
        raise ValueError("Expected beta/g [T,H]")
    if initial_state.shape != (1, heads, value.shape[-1], dk):
        raise ValueError("Expected single-batch state [1,H,Dv,Dk]")
    if not math.isfinite(scale):
        raise ValueError("scale must be finite")
    q, k, v = query.float(), key.float(), value.float()
    state = initial_state[0].float().clone()
    outputs = []
    for token in range(tokens):
        state = state * g[token].float().exp()[:, None, None]
        prediction = torch.matmul(state, k[token, :, :, None]).squeeze(-1)
        delta = (v[token] - prediction) * beta[token].float()[:, None]
        state = state + delta[:, :, None] * k[token, :, None, :]
        outputs.append(torch.matmul(state, (q[token] * scale)[:, :, None]).squeeze(-1))
    return torch.stack(outputs).to(query.dtype), state[None].to(initial_state.dtype)
