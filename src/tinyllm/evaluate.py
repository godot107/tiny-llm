"""Lesson 7: honest scores. Every model is scored on the whole held-out text, in bits per character.

Why not perplexity? Perplexity is per *token*. A char model predicts 1 character per step, a BPE model
~4. Guessing a whole word is harder than guessing a letter, so BPE perplexity is always "worse" even
when the model is better. Bits per character (bpc) puts both on the same ruler:

    bpc = total negative log-likelihood of the val text (in bits) / number of characters

Reading it: 8 bpc = no better than random bytes; lower = better; well-trained character models on
TinyShakespeare land around 1.5.

  python -m tinyllm.evaluate models/l3-char-modern models/l4-paper ...   # appends to results/eval.jsonl
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_model

from . import tokenizer as tok
from .baseline import NGram
from .model import GPT, Config

ROOT = Path(__file__).resolve().parents[2]


def load(model_dir, device="cpu"):
    d = Path(model_dir)
    model = GPT(Config(**json.loads((d / "config.json").read_text())))
    load_model(model, str(d / "model.safetensors"), device=device)
    return model.to(device).eval(), tok.load(d / "tokenizer.json")


@torch.no_grad()
def total_nll(model, ids, device="cpu", batch_size=32):
    """Sum of -ln p(token) over ids[1:], each predicted from up to block_size tokens before it.

    Non-overlapping windows: every token is scored exactly once. The first token of a window sees
    less context than the last, which costs a little; a sliding window would be fairer but slower.
    """
    T = model.cfg.block_size
    ids = torch.as_tensor(np.asarray(ids, dtype=np.int64))
    windows = [ids[s:s + T + 1] for s in range(0, len(ids) - 1, T)]   # overlap by 1: input + target
    full = [w for w in windows if len(w) == T + 1]
    groups = [full[i:i + batch_size] for i in range(0, len(full), batch_size)]
    groups += [[w] for w in windows if len(w) < T + 1]                 # the short tail on its own
    nll, n = 0.0, 0
    for g in groups:
        batch = torch.stack(g).to(device)
        logits, _ = model(batch[:, :-1])
        lp = torch.log_softmax(logits.float(), -1).gather(-1, batch[:, 1:, None])
        nll -= lp.sum().item()
        n += lp.numel()
    return nll, n


def bits_per_char(nll_nats, n_chars):
    return nll_nats / math.log(2) / n_chars


def score_model(model_dir, val_text, device="cpu"):
    model, t = load(model_dir, device)
    ids = t.encode(val_text)
    nll, n = total_nll(model, ids, device)
    # the first token is never predicted; charge it log2(V) bits so every character is paid for
    nll += math.log(t.vocab_size)
    return {"model": Path(model_dir).name, "params": model.n_params(), "tokens": len(ids),
            "chars": len(val_text), "chars_per_token": round(len(val_text) / len(ids), 3),
            "token_ppl": round(math.exp(nll / len(ids)), 3), "bpc": round(bits_per_char(nll, len(val_text)), 4)}


def score_ngram(n, t, train_text, val_text):
    train_ids, val_ids = t.encode(train_text), t.encode(val_text)
    ppl = NGram(n, t.vocab_size).fit(train_ids).perplexity(val_ids)
    nll = math.log(ppl) * (len(val_ids) - n + 1) + (n - 1) * math.log(t.vocab_size)
    return {"model": f"{n}-gram", "params": None, "tokens": len(val_ids), "chars": len(val_text),
            "chars_per_token": round(len(val_text) / len(val_ids), 3), "token_ppl": round(ppl, 3),
            "bpc": round(bits_per_char(nll, len(val_text)), 4)}


def main(argv=None):
    from .data import raw_text

    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+")
    p.add_argument("--corpus", default=None, help="default: read from the run's config in runs.jsonl")
    p.add_argument("--max-chars", type=int, default=None)
    p.add_argument("--ngram", type=int, nargs="*", default=[], help="also score n-gram baselines")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(argv)
    runs = {}
    if (ROOT / "results" / "runs.jsonl").exists():
        for line in open(ROOT / "results" / "runs.jsonl"):
            r = json.loads(line)
            runs[r["name"]] = r["args"]
    rows = []
    for m in a.models:
        args = runs.get(Path(m).name, {})
        corpus = a.corpus or args.get("corpus", "shakespeare")
        text = raw_text(corpus, a.max_chars or args.get("max_chars"))
        rows.append({"corpus": corpus, **score_model(m, text["val"], a.device)})
        print(rows[-1])
    if a.ngram:
        _, t = load(a.models[0])
        for n in a.ngram:
            rows.append({"corpus": corpus, **score_ngram(n, t, text["train"], text["val"])})
            print(rows[-1])
    (ROOT / "results").mkdir(exist_ok=True)
    with open(ROOT / "results" / "eval.jsonl", "a") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


if __name__ == "__main__":
    main()
