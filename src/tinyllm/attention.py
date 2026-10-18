"""Attention as written in "Attention Is All You Need" (Vaswani et al., 2017), section 3.2.

    Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V

Written out by hand; tests check it against torch.nn.functional.scaled_dot_product_attention.
"""
import math

import torch
from torch import nn

from .positional import apply_rope


def scaled_dot_product_attention(q, k, v, mask=None):
    """q: (..., Tq, d), k/v: (..., Tk, d), mask: bool (Tq, Tk), True = may attend.

    Returns (output, attention weights). The sqrt(d_k) keeps the dot products from growing with
    the head size, which would push softmax into regions with near-zero gradient (paper, 3.2.1).
    """
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    weights = scores.softmax(dim=-1)
    return weights @ v, weights


def causal_mask(t_q, t_k, device=None):
    """Query i (absolute position t_k - t_q + i) may see keys 0..its own position, never the future.

    With a KV-cache t_k > t_q: the new queries sit at the end of the sequence.
    """
    q_pos = torch.arange(t_k - t_q, t_k, device=device)[:, None]
    k_pos = torch.arange(t_k, device=device)[None, :]
    return k_pos <= q_pos


class MultiHeadAttention(nn.Module):
    """h heads of size d_model/h in parallel, concatenated, then projected (paper, 3.2.2)."""

    def __init__(self, d_model, n_heads, dropout=0.0, rope=False):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must split evenly into heads"
        self.n_heads, self.d_head, self.rope = n_heads, d_model // n_heads, rope
        self.qkv = nn.Linear(d_model, 3 * d_model)   # W^Q, W^K, W^V for all heads in one matmul
        self.out = nn.Linear(d_model, d_model)       # W^O
        self.drop = nn.Dropout(dropout)
        self.last_weights = None                     # kept for the attention-map plots

    def forward(self, x, cache=None):
        """x: (B, T, d_model). cache: dict with "k"/"v" (B, h, T_past, d_head), updated in place."""
        B, T, _ = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        start = 0 if cache is None or "k" not in cache else cache["k"].size(2)
        if self.rope:
            q, k = apply_rope(q, start), apply_rope(k, start)
        if cache is not None:
            if "k" in cache:
                k, v = torch.cat([cache["k"], k], dim=2), torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v
        y, w = scaled_dot_product_attention(q, k, v, causal_mask(T, k.size(2), x.device))
        self.last_weights = w.detach()
        y = y.transpose(1, 2).reshape(B, T, -1)       # concat heads
        return self.drop(self.out(y))
