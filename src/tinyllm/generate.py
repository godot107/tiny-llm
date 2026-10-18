"""Turning next-token probabilities into text.

temperature: <1 sharpens the distribution (safer, duller), >1 flattens it (wilder).
top_k: sample only from the k most likely tokens.
top_p (nucleus): sample from the smallest set whose probability adds up to p.
use_cache: keep each layer's keys and values so every step processes 1 new token, not the whole prefix.
"""
import torch


def filter_logits(logits, top_k=None, top_p=None):
    if top_k:
        kth = torch.topk(logits, min(top_k, logits.size(-1))).values[..., -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p is not None and top_p < 1.0:
        sorted_logits, order = logits.sort(descending=True)
        cum = sorted_logits.softmax(-1).cumsum(-1)
        drop = cum - sorted_logits.softmax(-1) > top_p        # keep the token that crosses p
        sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, order, sorted_logits)
    return logits


@torch.no_grad()
def generate(model, idx, max_new_tokens, temperature=1.0, top_k=None, top_p=None, use_cache=True, gen=None):
    """idx: (B, T) prompt ids. temperature=0 means greedy. Returns (B, T + max_new_tokens)."""
    model.eval()
    block = model.cfg.block_size
    caches = [{} for _ in model.blocks] if use_cache else None
    step_in = idx[:, -block:]
    for _ in range(max_new_tokens):
        if use_cache:
            if caches[0] and caches[0]["k"].size(2) + step_in.size(1) > block:
                caches = [{} for _ in model.blocks]           # context full: restart from the last window
                step_in = idx[:, -block:]
            logits, _ = model(step_in, caches=caches)
        else:
            logits, _ = model(idx[:, -block:])
        logits = logits[:, -1, :]
        if temperature == 0:
            nxt = logits.argmax(-1, keepdim=True)
        else:
            probs = filter_logits(logits / temperature, top_k, top_p).softmax(-1)
            nxt = torch.multinomial(probs, 1, generator=gen)
        idx = torch.cat([idx, nxt], dim=1)
        step_in = nxt
    return idx
