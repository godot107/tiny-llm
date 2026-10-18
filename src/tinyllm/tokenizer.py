"""Text -> integer ids and back.

CharTokenizer: one id per distinct character (TinyShakespeare has 65).
BPETokenizer: byte-level byte-pair encoding (Sennrich et al., 2016; GPT-2). Start from the 256 bytes,
then repeatedly merge the most frequent adjacent pair into a new token. Any text can be encoded
(it is all bytes underneath), and common words end up as single tokens.
"""
import json
import re
from collections import Counter

# Split into words with their leading space, runs of punctuation, and whitespace, so merges never
# cross a word boundary (GPT-2 does the same with a fancier regex).
PRE_SPLIT = re.compile(r" ?\w+| ?[^\w\s]+|\s+")


class CharTokenizer:
    def __init__(self, chars):
        self.chars = sorted(set(chars))
        self.stoi = {c: i for i, c in enumerate(self.chars)}

    @classmethod
    def train(cls, text):
        return cls(text)

    @property
    def vocab_size(self):
        return len(self.chars)

    def encode(self, text):
        return [self.stoi[c] for c in text]

    def decode(self, ids):
        return "".join(self.chars[i] for i in ids)

    def save(self, path):
        with open(path, "w") as f:
            json.dump({"kind": "char", "chars": self.chars}, f)


def _merge(ids, pair, new_id):
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    def __init__(self, merges):
        self.merges = {tuple(p): i for p, i in merges}          # (a, b) -> new id, in learned order
        self.vocab = {i: bytes([i]) for i in range(256)}
        for (a, b), i in sorted(self.merges.items(), key=lambda kv: kv[1]):
            self.vocab[i] = self.vocab[a] + self.vocab[b]

    @classmethod
    def train(cls, text, vocab_size):
        assert vocab_size >= 256
        # Count each distinct word once with its frequency: far faster than merging the raw text.
        words = Counter(PRE_SPLIT.findall(text))
        seqs = {w: list(w.encode("utf-8")) for w in words}
        merges = []
        for new_id in range(256, vocab_size):
            pairs = Counter()
            for w, n in words.items():
                s = seqs[w]
                for p in zip(s, s[1:]):
                    pairs[p] += n
            if not pairs:
                break
            best = max(pairs, key=pairs.get)
            merges.append((best, new_id))
            for w in words:
                seqs[w] = _merge(seqs[w], best, new_id)
        return cls(merges)

    @property
    def vocab_size(self):
        return len(self.vocab)

    def _encode_word(self, word):
        ids = list(word.encode("utf-8"))
        while len(ids) > 1:
            # apply the earliest-learned merge present, exactly as training did
            pair = min(zip(ids, ids[1:]), key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = _merge(ids, pair, self.merges[pair])
        return ids

    def encode(self, text):
        cache, out = {}, []
        for w in PRE_SPLIT.findall(text):
            if w not in cache:
                cache[w] = self._encode_word(w)
            out.extend(cache[w])
        return out

    def decode(self, ids):
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

    def save(self, path):
        with open(path, "w") as f:
            json.dump({"kind": "bpe", "merges": [[list(p), i] for p, i in self.merges.items()]}, f)


def load(path):
    with open(path) as f:
        d = json.load(f)
    return CharTokenizer(d["chars"]) if d["kind"] == "char" else BPETokenizer(d["merges"])
