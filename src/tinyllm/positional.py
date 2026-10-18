"""Where-am-I signals. Attention alone is order-blind: shuffle the tokens and it gives the same answer.

- sinusoidal: the paper's fixed sine/cosine waves added to the embeddings (section 3.5).
- learned: one trainable vector per position (GPT-2).
- RoPE: rotate q and k by an angle that grows with position, so q.k depends on the distance
  between tokens (Su et al., 2021; Llama and most current LLMs).
"""
import math

import torch


def sinusoidal(n_pos, d_model):
    """PE(pos, 2i) = sin(pos / 10000^(2i/d)), PE(pos, 2i+1) = cos(same)."""
    pos = torch.arange(n_pos, dtype=torch.float32)[:, None]
    div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
    pe = torch.zeros(n_pos, d_model)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


def apply_rope(x, start=0, base=10000.0):
    """x: (B, h, T, d_head), d_head even. Rotates each (even, odd) pair by angle pos * theta_i."""
    d = x.size(-1)
    theta = base ** (-torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d)
    pos = torch.arange(start, start + x.size(-2), device=x.device, dtype=torch.float32)
    ang = pos[:, None] * theta[None, :]                  # (T, d/2)
    cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out
