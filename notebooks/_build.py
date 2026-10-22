"""Builds and executes notebooks/walkthrough.ipynb.  .venv/bin/python notebooks/_build.py

Everything here runs on a CPU in about a minute. The GPU lessons (3-6) appear in the last section once
scripts/train_gpu.sh has written results/runs.jsonl; until then that section says so.
"""
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

HERE = Path(__file__).resolve().parent
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Building a tiny language model from "Attention Is All You Need"

A **language model** guesses the next piece of text. Ask it over and over and it writes. Every chatbot
you have heard of does exactly this, at enormous scale, using the **transformer** from Google's 2017
paper *Attention Is All You Need*.

This notebook walks through a transformer written from scratch in this repo (`src/tinyllm/`), one
piece at a time, and ends with the strongest test there is: loading OpenAI's real GPT-2 into our own
code and checking that it gives the same answers.
""")
code("""
import math, time, warnings
warnings.filterwarnings("ignore")
import matplotlib.pyplot as plt
import numpy as np
import torch
torch.manual_seed(0)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})
""")

# ---------------------------------------------------------------------------------------------------
md("""
## 1. Text becomes numbers: tokenizers

A model can only do arithmetic, so text is first cut into **tokens**, each given an id.

- **Character tokenizer:** one id per character. Tiny vocabulary (65 for Shakespeare), but long sequences.
- **Byte-pair encoding (BPE):** start from single bytes and repeatedly glue together the most common
  neighbouring pair. After enough merges, common words like " the" become a single token. GPT-2 does this
  with 50,257 tokens.

Here both are trained on TinyShakespeare (the first 1M characters).
""")
code("""
from tinyllm.data import raw_text
from tinyllm.tokenizer import BPETokenizer, CharTokenizer

text = raw_text("shakespeare")
char_tok = CharTokenizer.train(text["train"] + text["val"])
bpe_tok = BPETokenizer.train(text["train"][:300_000], vocab_size=512)

line = "First Citizen: Before we proceed any further, hear me speak."
for name, t in [("char", char_tok), ("BPE-512", bpe_tok)]:
    ids = t.encode(line)
    pieces = [t.decode([i]) for i in ids]
    print(f"{name:8s} vocab {t.vocab_size:4d} | {len(ids):2d} tokens | {pieces[:14]}")
""")
md("""
Same sentence, about half the tokens with BPE. Fewer tokens means the model can "see" more text in the
same context window, at the price of a bigger vocabulary to choose from at each step.
""")

# ---------------------------------------------------------------------------------------------------
md("""
## 2. Attention: each word decides which earlier words matter

To guess what comes after *"The cat sat on the mat because it"*, the model needs to know that *it*
probably means *the cat*. **Attention** lets every position look back at all earlier positions and
take a weighted average of what it finds:

$$\\text{Attention}(Q, K, V) = \\text{softmax}\\left(\\frac{QK^\\top}{\\sqrt{d_k}}\\right)V$$

In plain words: each token sends out a **query** ("what am I looking for?"), every token offers a
**key** ("what do I contain?"); matching query to key gives a score, softmax turns scores into weights
that add up to 1, and the output is the weighted mix of the **values**.

One rule makes it a *language* model: no peeking ahead. A **causal mask** blocks every position from
seeing the future, so training on "predict the next token" isn't cheating.
""")
code("""
from tinyllm.attention import causal_mask, scaled_dot_product_attention
import torch.nn.functional as F

q, k, v = (torch.randn(1, 1, 6, 8) for _ in range(3))
ours, w = scaled_dot_product_attention(q, k, v, causal_mask(6, 6))
ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
print("max difference from PyTorch's built-in attention:", (ours - ref).abs().max().item())

fig, ax = plt.subplots(1, 2, figsize=(8, 3.4))
ax[0].imshow(causal_mask(6, 6), cmap="Greys"); ax[0].set_title("causal mask (black = may look)")
ax[1].imshow(w[0, 0], cmap="viridis"); ax[1].set_title("attention weights (random q, k)")
for a in ax: a.set_xlabel("looks at position"); a.set_ylabel("position")
plt.tight_layout()
""")
md("""
The hand-written version matches PyTorch's optimised one to rounding error, and the weights are zero
above the diagonal: nobody sees the future. The model runs several of these **heads** side by side
(multi-head attention), each free to learn a different kind of relationship.
""")

# ---------------------------------------------------------------------------------------------------
md("""
## 3. Word order: positional signals

Attention alone is order-blind: shuffle the words and the weighted averages come out the same. So the
model needs to be told where each token sits.

- **The paper (2017):** add fixed sine and cosine waves of different speeds to each token's vector, like
  a binary clock with smooth hands.
- **Today (RoPE, used by Llama and most current LLMs):** *rotate* each query and key by an angle that grows
  with position. Then the query-key score depends only on *how far apart* two tokens are.
""")
code("""
from tinyllm.positional import apply_rope, sinusoidal

pe = sinusoidal(100, 64)
plt.figure(figsize=(8, 2.6))
for i in (0, 4, 10, 20):
    plt.plot(pe[:, 2 * i], label=f"dimension {2 * i}")
plt.xlabel("position in the text"); plt.legend(fontsize=8, ncol=4); plt.title("the paper's sinusoidal positions")

qv, kv = torch.randn(1, 1, 1, 8), torch.randn(1, 1, 1, 8)
dot = lambda m, n: (apply_rope(qv, m) * apply_rope(kv, n)).sum().item()
print(f"RoPE score, positions (3, 1): {dot(3, 1):.4f}   positions (50, 48): {dot(50, 48):.4f}   -> same gap, same score")
""")

# ---------------------------------------------------------------------------------------------------
md("""
## 4. The whole model, and what "untrained" means

A transformer **block** is attention followed by a small two-layer network, each wrapped with a
shortcut connection and layer normalisation. Stack a few blocks, add a final layer that scores every
token in the vocabulary, and that's the model.

Before training it should know nothing: every next character equally likely. The loss (cross-entropy)
for uniform guessing over V options is ln(V). A useful first sanity check.
""")
code("""
from tinyllm.data import get_batch, prepare
from tinyllm.model import GPT, Config

tok, arrays = prepare("shakespeare", "char")
cfg = Config(vocab_size=tok.vocab_size, block_size=64, d_model=64, n_layers=2, n_heads=4, d_ff=256, dropout=0.0)
model = GPT(cfg)
x, y = get_batch(arrays["train"], 32, 64, "cpu")
print(f"{model.n_params():,} parameters")
print(f"loss before training: {model(x, y)[1].item():.3f}   ln(V) = ln({tok.vocab_size}) = {math.log(tok.vocab_size):.3f}")
""")

# ---------------------------------------------------------------------------------------------------
md("""
## 5. A tiny training run (CPU, ~30 seconds)

This is a toy run to show the mechanics. The real runs (lesson 3 onward) are 50x bigger and use the GPU.

Training is just: show the model a random 64-character slice, ask it to predict each next character,
nudge the weights to make the right answers a bit more likely, repeat.
""")
code("""
opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
g = torch.Generator().manual_seed(0)
losses, t0 = [], time.time()
for step in range(400):
    x, y = get_batch(arrays["train"], 32, 64, "cpu", g)
    _, loss = model(x, y)
    opt.zero_grad(); loss.backward(); opt.step()
    losses.append(loss.item())
print(f"400 steps in {time.time() - t0:.0f}s, loss {losses[0]:.2f} -> {np.mean(losses[-20:]):.2f}")
plt.figure(figsize=(7, 2.6)); plt.plot(losses, lw=0.8); plt.xlabel("step"); plt.ylabel("training loss")
""")
code("""
from tinyllm.generate import generate
prompt = torch.tensor([tok.encode("ROMEO:")])
print(tok.decode(generate(model, prompt, 200, temperature=0.8, top_k=20, gen=torch.Generator().manual_seed(1))[0].tolist()))
""")
md("""
Not Shakespeare, but it has learned names in capitals followed by colons, line breaks and word-like
chunks, from nothing, in 400 steps.
""")

# ---------------------------------------------------------------------------------------------------
md("""
## 6. Is it actually any good? Honest evaluation

Samples that *look* good prove little. The honest test is a number on text the model never trained on,
compared with a simple baseline.

- **Baseline:** an *n-gram* model just counts which character followed the previous n-1 characters.
- **Score:** **bits per character (bpc)**, the average surprise per character on held-out text. Lower is
  better; 6 bits is pure guessing among 65 characters. Unlike perplexity it can compare a character
  model with a BPE model fairly, because both are charged per character of the same text.
""")
code("""
from tinyllm.evaluate import bits_per_char, score_ngram, total_nll

val = text["val"][:20_000]
model.eval()
nll, _ = total_nll(model, tok.encode(val))
rows = [score_ngram(n, tok, text["train"], val) for n in (1, 2, 3, 4)]
rows.append({"model": "tiny transformer (400 steps)", "bpc": round(bits_per_char(nll + math.log(tok.vocab_size), len(val)), 3)})
for r in rows:
    print(f"{r['model']:30s} {r['bpc']:.3f} bits/char")
""")
md("""
After 8 seconds of training the tiny transformer is roughly level with the 3-gram and still behind the
4-gram. Clearly beating the best n-gram on held-out text is the bar lesson 3 has to clear on the GPU,
with a model 30x bigger trained on about 50x more text.
""")

# ---------------------------------------------------------------------------------------------------
md("""
## 7. The proof: OpenAI's GPT-2, running in our code

GPT-2 small (124 million parameters, 2019) is exactly this architecture, just bigger: 12 blocks, 12
heads, 768-dimensional vectors, 1,024-token context. If our code is right, loading OpenAI's trained
weights into it must give the **same numbers** as the standard Hugging Face implementation. A single
transposed matrix or misplaced mask would show up immediately.
""")
code("""
import tiktoken
from safetensors.torch import load_file
from transformers import GPT2Config, GPT2LMHeadModel
from tinyllm.gpt2 import download, from_hf_state

sd = load_file(download())                     # 548 MB, downloaded once into data/gpt2/
gpt2 = from_hf_state(sd)
hf = GPT2LMHeadModel(GPT2Config()).eval(); hf.transformer.load_state_dict(sd, strict=False)
enc = tiktoken.get_encoding("gpt2")

x = torch.tensor([enc.encode("The transformer architecture changed machine learning because")])
with torch.no_grad():
    diff = (gpt2(x)[0] - hf(x).logits).abs().max().item()
ours_out = generate(gpt2, x, 25, temperature=0)
hf_out = hf.generate(x, max_new_tokens=25, do_sample=False, pad_token_id=50256)
print(f"largest logit difference: {diff:.1e}   identical continuation: {torch.equal(ours_out, hf_out)}")
print(enc.decode(ours_out[0].tolist()))
""")
md("""
### What GPT-2 attends to

Below: for the word *it*, how much weight each of the 12 heads in one layer puts on each earlier word.
The layer shown is the one whose strongest head looks hardest at *cat*, so it is hand-picked, not typical.

Two things to see. One head puts most of its weight on *cat*: the model has learned, with no one
telling it, what *it* most likely refers to. And most other heads park their weight on the very first
word, *The*. That is a known habit of trained transformers (an "attention sink"): when a head has
nothing useful to look at, the first token serves as a do-nothing default.
""")
code("""
s = "The cat sat on the mat because it"
ids = enc.encode(s); words = [enc.decode([i]) for i in ids]
with torch.no_grad():
    gpt2(torch.tensor([ids]))
best = max(range(12), key=lambda L: gpt2.blocks[L].attn.last_weights[0, :, -1, 1].max().item())
w = gpt2.blocks[best].attn.last_weights[0, :, -1, :]          # (heads, positions): row = "it"
plt.figure(figsize=(7, 3.6)); plt.imshow(w, cmap="viridis", aspect="auto")
plt.xticks(range(len(words)), words, rotation=30); plt.ylabel("head"); plt.colorbar(label="attention weight")
plt.title(f"layer {best}: where 'it' looks")
""")

# ---------------------------------------------------------------------------------------------------
md("""
## 8. Why generation is fast: the KV-cache

Writing one token at a time naively means re-reading the whole text so far at every step. But earlier
tokens' keys and values never change, so the model can keep them (the **KV-cache**) and process only the
newest token. Same output, much less work. It is also why long chats cost memory: the cache grows with
every token.
""")
code("""
x = torch.tensor([enc.encode("Once upon a time")])
timing = {}
for use_cache in (False, True):
    t0 = time.time(); out = generate(gpt2, x, 60, temperature=0, use_cache=use_cache); timing[use_cache] = time.time() - t0
    if not use_cache: ref_out = out
print(f"without cache {timing[False]:.1f}s, with cache {timing[True]:.1f}s ({timing[False] / timing[True]:.1f}x faster), "
      f"same text: {torch.equal(out, ref_out)}")
""")

# ---------------------------------------------------------------------------------------------------
md("""
## 9. Sampling knobs: how adventurous the model is

The model outputs a probability for every token. **Temperature** reshapes them before picking:
below 1 the favourite wins more often (safe, repetitive), above 1 long shots get a chance (creative,
then nonsense). **Top-k** and **top-p** simply cut off the unlikely tail.
""")
code("""
x = torch.tensor([enc.encode("My favourite food is")])
with torch.no_grad():
    logits = gpt2(x)[0][0, -1]
top = torch.topk(logits, 8).indices
fig, ax = plt.subplots(1, 3, figsize=(10, 2.8), sharey=True)
for a, T in zip(ax, (0.5, 1.0, 2.0)):
    p = (logits / T).softmax(-1)[top]
    a.bar([enc.decode([i]) for i in top], p); a.set_title(f"temperature {T}"); a.tick_params(axis="x", rotation=60)
ax[0].set_ylabel("probability"); plt.tight_layout()
for T in (0.7, 1.3):
    out = generate(gpt2, x, 20, temperature=T, top_p=0.95, gen=torch.Generator().manual_seed(0))
    print(f"T={T}:", enc.decode(out[0].tolist()).replace("\\n", " "))
""")

# ---------------------------------------------------------------------------------------------------
md("""
## 10. GPU lessons: results

Lessons 3-6 (the first real model, the 2017-paper-vs-today comparison, TinyStories, and scaling) run
from `scripts/train_gpu.sh`. This section reads whatever runs exist in `results/`.

The two corpora get separate charts: Shakespeare is scored per character and TinyStories per BPE token
(about 4 characters), so their losses are in different units. The bits-per-character table below is
the one ruler that covers both.
""")
code("""
import json
from pathlib import Path
runs_path = Path("../results/runs.jsonl")
runs = {}
for l in (open(runs_path) if runs_path.exists() else []):
    r = json.loads(l); runs[r["name"]] = r          # latest run of each name
if not runs:
    print("No GPU runs yet (scripts/train_gpu.sh). Re-run notebooks/_build.py afterwards.")
else:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, corpus, title in [(axes[0], "shakespeare", "Shakespeare, char-level (5k steps)"),
                              (axes[1], "tinystories", "TinyStories, BPE (10k steps)")]:
        for r in runs.values():
            if r["args"]["corpus"] != corpus or r["name"].startswith("sh-"):
                continue                                 # sh-* re-runs listed in the table below
            h = r["history"]; ax.plot([e["step"] for e in h], [e["val"] for e in h], label=r["name"])
        ax.set_title(title, fontsize=10); ax.set_xlabel("step"); ax.set_ylabel("validation loss")
        ax.legend(fontsize=7, ncol=2, frameon=False)
    axes[0].set_ylim(1.4, 2.2); axes[1].set_ylim(1.5, 3.0)
    for r in runs.values():
        if r["name"].startswith("sh-"):
            continue
        h = r["history"]; b = min(h, key=lambda e: e["val"])
        print(f"{r['name']:16s} {r['params'] / 1e6:5.2f}M  best val {b['val']:.3f} at step {b['step']:5d}"
              f"  final val {h[-1]['val']:.3f}")
""")
md("""
**Shakespeare overfits.** The training text is only about 1M characters and 5,000 steps shows it to the
model about 80 times. Every curve bottoms out around step 1,500-2,500 and then climbs: the model is
memorising the training text. These first runs saved the step-5,000 weights, so their scores mostly
measure how fast each recipe memorises. The re-run below keeps each run's best-step weights instead.

**TinyStories doesn't.** With 50M training tokens, all three sizes are still improving at the end, and
bigger is better.
""")
code("""
eval_path = Path("../results/eval.jsonl")
if eval_path.exists():
    ev = {}
    for l in open(eval_path):
        e = json.loads(l); ev[(e["corpus"], e["model"])] = e          # latest score of each model
    print(f"{'corpus':12s} {'model':16s} {'params':>8s} {'bits/char':>9s}")
    for e in sorted(ev.values(), key=lambda e: (e["corpus"], e["bpc"])):
        if e["model"].startswith("sh-"):
            continue
        size = f"{e['params'] / 1e6:.2f}M" if e["params"] else "n-gram"
        print(f"{e['corpus']:12s} {e['model']:16s} {size:>8s} {e['bpc']:9.3f}")
""")
md("""
Bits per character on the whole held-out text, weights from the **last** step. On TinyStories every
transformer beats the n-grams by a wide margin. On Shakespeare the modern recipe, kept training too
long, falls to the 4-gram's level; at its best step it would have scored about 2.2 bits per character.
The fix is to keep the best-step weights before comparing recipes, which the re-run does.

**The re-run: best-step weights, 3 seeds per recipe.** Runs with the same seed see the same training
batches, so each recipe is compared with the modern one seed by seed.
""")
code("""
import numpy as np
recipes = ["modern", "paper", "postln", "sinusoid", "learned", "noam", "untied"]
if eval_path.exists() and all(("shakespeare", f"sh-{r}-s{s}") in ev for r in recipes for s in (1, 2, 3)):
    bpc = {r: np.array([ev[("shakespeare", f"sh-{r}-s{s}")]["bpc"] for s in (1, 2, 3)]) for r in recipes}
    print(f"{'recipe':9s} {'bits/char':>9s}   vs modern (95% range, paired by seed)")
    for r in sorted(recipes, key=lambda r: bpc[r].mean()):
        d = bpc[r] - bpc["modern"]; half = 4.303 * d.std(ddof=1) / np.sqrt(3)   # t(0.975, df=2)
        gap = "" if r == "modern" else f"{d.mean():+.3f} ({d.mean() - half:+.3f} to {d.mean() + half:+.3f})"
        print(f"{r:9s} {bpc[r].mean():9.3f}   {gap}")
    print(f"{'4-gram':9s} {ev[('shakespeare', '4-gram')]['bpc']:9.3f}")
else:
    print("Re-run not done yet: scripts/rerun_shakespeare.sh")
""")
md("""
All seven recipes land within 0.04 bits of each other and every 95% range includes zero: at 3M
parameters and 1M characters, none of the paper's choices measurably matters. All of them beat the
4-gram clearly (about 2.16 vs 2.57). What mattered was stopping before the model memorised.
""")

md("""
## Summary

- A transformer is a short stack of simple pieces: tokens -> vectors, attention (with a causal mask),
  a small feed-forward network, repeated, then a score for every possible next token.
- Each piece here was written by hand and checked: attention against PyTorch, positions against the
  paper's formula, cached generation against full recomputation, and the whole model against GPT-2.
- "Looks fluent" is not a measurement. Held-out bits per character against an n-gram baseline is.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
ExecutePreprocessor(timeout=900, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(HERE)}})
nbf.write(nb, HERE / "walkthrough.ipynb")
print("wrote", HERE / "walkthrough.ipynb")
