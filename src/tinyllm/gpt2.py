"""Lesson 8: the proof. Load OpenAI's GPT-2 small (124M) weights into *this* code, unchanged.

If our attention, blocks, positions and layer norms are right, our model gives the same next-token
probabilities as Hugging Face's GPT-2 and continues text the same way. Any bug (a transposed
weight, a wrong mask, a missing scale) shows up as different numbers.

GPT-2 is the decoder-only transformer with: pre-LN, learned positions, tied embeddings,
GELU (tanh approximation), 12 layers x 12 heads x 768 dims, 1024-token context, 50,257 BPE tokens.

  python -m tinyllm.gpt2 "The meaning of life is"     # downloads 548 MB once into data/gpt2/
"""
import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file

from .model import GPT, Config

ROOT = Path(__file__).resolve().parents[2]
GPT2_SMALL = Config(vocab_size=50257, block_size=1024, d_model=768, n_layers=12, n_heads=12, d_ff=3072,
                    dropout=0.0, norm="pre", pos="learned", tie_weights=True, gelu="tanh")


def download(repo="openai-community/gpt2"):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo, "model.safetensors", local_dir=ROOT / "data" / "gpt2")


def from_hf_state(sd, cfg=GPT2_SMALL):
    """Map Hugging Face GPT-2 tensor names onto ours.

    HF stores its linear layers as "Conv1D" with the weight as (in, out); nn.Linear wants (out, in),
    hence the .t(). c_attn packs Q, K, V side by side, the same order as our qkv layer.
    """
    sd = {k.removeprefix("transformer."): v for k, v in sd.items()}
    ours = {"tok.weight": sd["wte.weight"], "pos.weight": sd["wpe.weight"],
            "ln_f.weight": sd["ln_f.weight"], "ln_f.bias": sd["ln_f.bias"]}
    for i in range(cfg.n_layers):
        h, b = f"h.{i}.", f"blocks.{i}."
        for src, dst in [("ln_1", "ln1"), ("ln_2", "ln2")]:
            ours[b + dst + ".weight"], ours[b + dst + ".bias"] = sd[h + src + ".weight"], sd[h + src + ".bias"]
        for src, dst in [("attn.c_attn", "attn.qkv"), ("attn.c_proj", "attn.out"),
                         ("mlp.c_fc", "ff.0"), ("mlp.c_proj", "ff.2")]:
            ours[b + dst + ".weight"] = sd[h + src + ".weight"].t().contiguous()
            ours[b + dst + ".bias"] = sd[h + src + ".bias"]
    model = GPT(cfg)
    missing, unexpected = model.load_state_dict(ours, strict=False)
    assert set(missing) <= {"head.weight"} and not unexpected, (missing, unexpected)   # head is tied to tok
    return model.eval()


def load_gpt2():
    return from_hf_state(load_file(download()))


def main(argv=None):
    import tiktoken

    from .generate import generate

    p = argparse.ArgumentParser()
    p.add_argument("prompt", nargs="?", default="The meaning of life is")
    p.add_argument("--tokens", type=int, default=30)
    a = p.parse_args(argv)
    enc = tiktoken.get_encoding("gpt2")
    model = load_gpt2()
    out = generate(model, torch.tensor([enc.encode(a.prompt)]), a.tokens, temperature=0)
    print(enc.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
