"""Corpora, tokenized once into uint16 arrays under data/<corpus>/<tokenizer>/.

shakespeare: TinyShakespeare, 1.1 MB, the classic char-level toy. Split 90/10 by position.
tinystories: TinyStories (Eldan & Li, 2023), short stories in words a 4-year-old knows; built so a
  model of a few million parameters can write grammatical, coherent text. Uses its own train/valid files.
"""
import urllib.request
from pathlib import Path

import numpy as np
import torch

from . import tokenizer as tok

ROOT = Path(__file__).resolve().parents[2] / "data"
UA = {"User-Agent": "tiny-llm/0.1 (contact@willieman.com)"}
SOURCES = {
    "shakespeare": {
        "all": "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
    },
    "tinystories": {
        "train": "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-train.txt",
        "val": "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt",
    },
}


def download(url, dest):
    dest = Path(dest)
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".part")
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA)) as r, open(tmp, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        tmp.rename(dest)
    return dest


def raw_text(corpus, max_chars=None):
    """Returns {"train": str, "val": str}. max_chars caps train (TinyStories train is 1.9 GB)."""
    d = ROOT / corpus
    if corpus == "shakespeare":
        text = download(SOURCES[corpus]["all"], d / "input.txt").read_text()
        cut = int(0.9 * len(text))
        return {"train": text[:cut][:max_chars], "val": text[cut:]}
    out = {}
    for split, url in SOURCES[corpus].items():
        with open(download(url, d / f"{split}.txt"), encoding="utf-8") as f:
            out[split] = f.read(max_chars if split == "train" else -1) if max_chars else f.read()
    return out


def prepare(corpus, kind="char", vocab_size=4096, max_chars=None, bpe_train_chars=5_000_000):
    """Tokenize once and cache. Returns (tokenizer, {"train": np.ndarray, "val": np.ndarray})."""
    out = ROOT / corpus / (kind if kind == "char" else f"bpe{vocab_size}")
    if max_chars:
        out = out.with_name(out.name + f"-{max_chars}")
    tpath = out / "tokenizer.json"
    if tpath.exists() and all((out / f"{s}.bin").exists() for s in ("train", "val")):
        return tok.load(tpath), {s: np.fromfile(out / f"{s}.bin", dtype=np.uint16) for s in ("train", "val")}
    text = raw_text(corpus, max_chars)
    if kind == "char":
        t = tok.CharTokenizer.train(text["train"] + text["val"])   # alphabet only: no leakage of statistics
    else:
        t = tok.BPETokenizer.train(text["train"][:bpe_train_chars], vocab_size)  # merges from train only
    out.mkdir(parents=True, exist_ok=True)
    t.save(tpath)
    arrays = {}
    for s, txt in text.items():
        arrays[s] = np.array(t.encode(txt), dtype=np.uint16)
        arrays[s].tofile(out / f"{s}.bin")
    return t, arrays


def get_batch(arr, batch_size, block_size, device, gen=None):
    """Random windows; y is x shifted one token left: predict the next token at every position."""
    ix = torch.randint(len(arr) - block_size - 1, (batch_size,), generator=gen)
    x = torch.stack([torch.from_numpy(arr[i:i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(arr[i + 1:i + 1 + block_size].astype(np.int64)) for i in ix])
    return x.to(device), y.to(device)
