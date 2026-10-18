# Plan

| lesson | status | question | where in the code |
|---|---|---|---|
| 1. Tokenizers | built + tested | how does text become numbers? char vs byte-level BPE | `tokenizer.py` |
| 2. Attention and the block | built + tested | softmax(QKᵀ/√d)V by hand = PyTorch's; the causal mask really hides the future | `attention.py`, `positional.py`, `model.py` |
| 3. First model: TinyShakespeare, char-level | queued (GPU) | does a 3.2M-param model beat a 5-gram? | `train.py`, `baseline.py` |
| 4. The 2017 paper vs today | queued (GPU) | post-LN, sinusoidal positions, Noam schedule, tied weights: which switch matters? | `--norm --pos --schedule --no-tie` |
| 5. TinyStories + BPE + sampling | queued (GPU) | coherent stories from ~4M params; temperature / top-k / top-p; KV-cache speedup | `generate.py` |
| 6. Scaling | queued (GPU) | loss vs model size at a fixed token budget (0.9M / 4.2M / 12.2M) | `scripts/train_gpu.sh` |
| 7. Honest evaluation | todo | perplexity per token is not comparable across tokenizers: convert to bits per character; held-out only; seeds | todo: `evaluate.py` |
| 8. Optional | todo | (a) the paper's full encoder-decoder on Multi30k de→en, or (b) load GPT-2 small weights into this code and match HF's logits | todo |

Then: an executed walkthrough notebook (`notebooks/`) and a blog draft, written for a general audience.

## Decisions

- **Decoder-only first.** The paper is an encoder-decoder for translation; every GPT-style LLM keeps only
  the decoder stack (masked self-attention + feed-forward). Lesson 4 puts the paper's choices back one at
  a time, lesson 8a builds the full encoder-decoder if wanted.
- **Defaults are modern** (pre-LN, RoPE, cosine LR with warmup, AdamW, GELU, tied embeddings); the paper's
  choices are switches, not a separate codebase, so ablations differ by exactly one flag.
- Every piece is hand-written and checked against a reference: attention vs `F.scaled_dot_product_attention`,
  KV-cache generation vs full recompute, sinusoidal table vs the paper's formula, RoPE's
  "only the distance matters" property, initial loss = ln(V).
- Weights saved as safetensors, never pickle.
- GTX 1660 (Turing, 6 GB): fp16 autocast only. The biggest planned run is 12M params, block 256, batch 64.
- TinyStories train is 1.9 GB; runs cap it at 200M characters (`--max-chars`). BPE merges are learned from
  the first 5M train characters only; val never shapes the tokenizer.

## Things to watch in the results

- Post-LN without warmup often diverges or trains slower: that's *why* everyone moved to pre-LN.
- The Noam schedule's peak LR is tied to d_model (≈ 0.0031 at d=256, warmup 400). Its LR is a different
  scale from the cosine runs, so lesson 4 compares "paper recipe" vs "modern recipe", not one knob alone.
- Generated text looking good is not evidence. Val loss vs the n-gram baseline is.
