"""The bar a transformer has to clear: an n-gram model (predict the next token from the previous n-1).

Perplexity = exp(average cross-entropy): "as unsure as choosing uniformly among this many tokens".
Uniform guessing over V tokens scores V; a perfect model scores 1.
"""
import math
from collections import Counter, defaultdict


class NGram:
    def __init__(self, n, vocab_size, k=0.1):
        self.n, self.V, self.k = n, vocab_size, k        # add-k smoothing so unseen tokens aren't p=0
        self.ctx_counts, self.counts = Counter(), defaultdict(Counter)

    def fit(self, ids):
        ids = list(ids)
        for i in range(self.n - 1, len(ids)):
            ctx = tuple(ids[i - self.n + 1:i])
            self.counts[ctx][ids[i]] += 1
            self.ctx_counts[ctx] += 1
        return self

    def prob(self, ctx, tok):
        return (self.counts[ctx][tok] + self.k) / (self.ctx_counts[ctx] + self.k * self.V)

    def perplexity(self, ids):
        ids = list(ids)
        nll = sum(-math.log(self.prob(tuple(ids[i - self.n + 1:i]), ids[i])) for i in range(self.n - 1, len(ids)))
        return math.exp(nll / (len(ids) - self.n + 1))


if __name__ == "__main__":
    # python -m tinyllm.baseline --corpus shakespeare --tokenizer char --n 1 2 3 4 5
    import argparse
    import json
    from pathlib import Path

    from .data import prepare

    p = argparse.ArgumentParser()
    p.add_argument("--corpus", default="shakespeare")
    p.add_argument("--tokenizer", default="char", choices=["char", "bpe"])
    p.add_argument("--vocab-size", type=int, default=4096)
    p.add_argument("--max-chars", type=int, default=None)
    p.add_argument("--n", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    a = p.parse_args()
    tok, arr = prepare(a.corpus, a.tokenizer, a.vocab_size, a.max_chars)
    rows = []
    for n in a.n:
        ppl = NGram(n, tok.vocab_size).fit(arr["train"].tolist()).perplexity(arr["val"].tolist())
        rows.append({"corpus": a.corpus, "tokenizer": a.tokenizer, "n": n, "val_ppl": round(ppl, 3)})
        print(rows[-1])
    out = Path(__file__).resolve().parents[2] / "results" / "baseline.jsonl"
    with open(out, "a") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
