"""A decoder-only transformer: the right half of the paper's figure 1, minus the cross-attention.

Switches let the lessons compare the 2017 paper with what current LLMs do:
  norm="post" (paper: x = LN(x + sublayer(x)))  vs  "pre" (GPT-2 on: x = x + sublayer(LN(x)))
  pos="sinusoidal" (paper) | "learned" (GPT-2) | "rope" (Llama)
  tie_weights: share the input embedding with the output layer (paper, section 3.4)
"""
import math
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .attention import MultiHeadAttention
from .positional import sinusoidal


@dataclass
class Config:
    vocab_size: int = 256
    block_size: int = 256        # context length
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 1024             # paper: 4 x d_model
    dropout: float = 0.1
    norm: str = "pre"
    pos: str = "rope"
    tie_weights: bool = True
    gelu: str = "none"           # "tanh" = the approximation GPT-2 was trained with

    def to_dict(self):
        return asdict(self)


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.pre = cfg.norm == "pre"
        self.ln1, self.ln2 = nn.LayerNorm(cfg.d_model), nn.LayerNorm(cfg.d_model)
        self.attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.dropout, rope=cfg.pos == "rope")
        # Position-wise feed-forward (paper, 3.3). The paper uses ReLU; GELU is the GPT default.
        self.ff = nn.Sequential(nn.Linear(cfg.d_model, cfg.d_ff), nn.GELU(approximate=cfg.gelu),
                                nn.Linear(cfg.d_ff, cfg.d_model), nn.Dropout(cfg.dropout))

    def forward(self, x, cache=None):
        if self.pre:
            x = x + self.attn(self.ln1(x), cache)
            return x + self.ff(self.ln2(x))
        x = self.ln1(x + self.attn(x, cache))
        return self.ln2(x + self.ff(x))


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        assert cfg.norm in ("pre", "post") and cfg.pos in ("sinusoidal", "learned", "rope")
        self.cfg = cfg
        self.tok = nn.Embedding(cfg.vocab_size, cfg.d_model)
        if cfg.pos == "learned":
            self.pos = nn.Embedding(cfg.block_size, cfg.d_model)
        elif cfg.pos == "sinusoidal":
            self.register_buffer("pe", sinusoidal(cfg.block_size, cfg.d_model), persistent=False)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.ln_f = nn.LayerNorm(cfg.d_model) if cfg.norm == "pre" else nn.Identity()
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.apply(self._init)
        if cfg.tie_weights:
            self.head.weight = self.tok.weight

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())    # tied weights counted once

    def forward(self, idx, targets=None, caches=None):
        """idx: (B, T) token ids. caches: one dict per layer for incremental decoding."""
        B, T = idx.shape
        start = 0 if not caches or "k" not in caches[0] else caches[0]["k"].size(2)
        assert start + T <= self.cfg.block_size, f"sequence {start + T} > block_size {self.cfg.block_size}"
        x = self.tok(idx)
        if self.cfg.pos == "learned":
            x = x + self.pos(torch.arange(start, start + T, device=idx.device))
        elif self.cfg.pos == "sinusoidal":
            # paper, 3.4: scale embeddings by sqrt(d_model) so the +-1 sine waves don't drown them
            x = x * math.sqrt(self.cfg.d_model) + self.pe[start:start + T]
        x = self.drop(x)
        for i, blk in enumerate(self.blocks):
            x = blk(x, None if caches is None else caches[i])
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss
