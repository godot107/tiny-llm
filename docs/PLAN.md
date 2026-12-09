# Plan

| lesson | status | question | where in the code |
|---|---|---|---|
| 1. Tokenizers | built + tested | how does text become numbers? char vs byte-level BPE | `tokenizer.py` |
| 2. Attention and the block | built + tested | softmax(QKᵀ/√d)V by hand = PyTorch's; the causal mask really hides the future | `attention.py`, `positional.py`, `model.py` |
| 3. First model: TinyShakespeare, char-level | **done** 2026-10-22: 2.16 bpc vs 4-gram 2.57 with best-step weights; overfits after ~2k steps | does a 3.2M-param model beat a 5-gram? | `train.py`, `baseline.py` |
| 4. The 2017 paper vs today | **done** 2026-10-22: 7 recipes x 3 seeds, best-step weights: all within 0.04 bpc, every paired 95% CI includes 0 (`scripts/rerun_shakespeare.sh`) | post-LN, sinusoidal positions, Noam schedule, tied weights: which switch matters? | `--norm --pos --schedule --no-tie` |
| 5. TinyStories + BPE + sampling | **done** 2026-10-22: coherent stories; transformers 0.59-0.81 bpc vs 3-gram 1.23 | coherent stories from ~4M params; temperature / top-k / top-p; KV-cache speedup | `generate.py` |
| 6. Scaling | **done** 2026-10-22: 0.81 / 0.65 / 0.59 bpc for 0.9M / 4.2M / 12.2M; largest still improving; 6b 2026-12-08: 0.56 / 0.53 for 27.3M / 88.2M | loss vs model size at a fixed token budget (0.9M / 4.2M / 12.2M) | `scripts/train_gpu.sh` |
| 7. Honest evaluation | **done**: bpc for every run + n-grams in results/eval.jsonl | per-token perplexity can't compare tokenizers, so every model is scored in bits per character on the whole held-out text, next to n-grams | `evaluate.py` |
| 8. GPT-2 in our code | **done** | OpenAI's GPT-2 small weights loaded into this code: largest logit difference vs Hugging Face 6e-5, identical greedy text | `gpt2.py` |
| 9. Optional | todo | the paper's full encoder-decoder on Multi30k de→en | todo |

Blog draft: [blog.md](../blog.md). Walkthrough: `notebooks/walkthrough.ipynb` (built by `notebooks/_build.py`, ~40 s on CPU) covers lessons 1, 2, 7, 8, the KV-cache and sampling; section 10 shows the GPU runs (README "What we found").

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
