import math

import pytest
import torch
from torch.nn import functional as F

from tinyllm.attention import causal_mask, scaled_dot_product_attention
from tinyllm.baseline import NGram
from tinyllm.generate import filter_logits, generate
from tinyllm.model import GPT, Config
from tinyllm.positional import apply_rope, sinusoidal
from tinyllm.tokenizer import BPETokenizer, CharTokenizer
from tinyllm.train import lr_at

TEXT = "the cat sat on the mat. the cat ate the rat! " * 20 + "Ünïcödé ✓ works too.\n"


def tiny(**kw):
    base = dict(vocab_size=50, block_size=32, d_model=32, n_layers=2, n_heads=4, d_ff=64, dropout=0.0)
    return GPT(Config(**{**base, **kw}))


# --- tokenizers ---------------------------------------------------------------------------------
def test_char_roundtrip():
    t = CharTokenizer.train(TEXT)
    assert t.decode(t.encode(TEXT)) == TEXT


def test_bpe_roundtrip_and_compresses():
    t = BPETokenizer.train(TEXT, 300)
    ids = t.encode(TEXT)
    assert t.decode(ids) == TEXT
    assert len(ids) < len(TEXT.encode()) / 2          # frequent words became single tokens
    assert t.decode(t.encode("unseen zebra ☃")) == "unseen zebra ☃"   # byte fallback


# --- attention ----------------------------------------------------------------------------------
def test_attention_matches_pytorch():
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 4, 10, 8) for _ in range(3))
    ours, w = scaled_dot_product_attention(q, k, v, causal_mask(10, 10))
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert torch.allclose(ours, ref, atol=1e-5)
    assert torch.allclose(w.sum(-1), torch.ones(2, 4, 10))
    assert torch.all(w.triu(1) == 0)                  # no weight on the future


@pytest.mark.parametrize("pos", ["sinusoidal", "learned", "rope"])
@pytest.mark.parametrize("norm", ["pre", "post"])
def test_no_peeking_at_future(pos, norm):
    """Changing token 7 must not change the predictions at positions 0..6."""
    torch.manual_seed(0)
    m = tiny(pos=pos, norm=norm).eval()
    x = torch.randint(50, (1, 12))
    x2 = x.clone()
    x2[0, 7:] = (x2[0, 7:] + 1) % 50
    a, _ = m(x)
    b, _ = m(x2)
    assert torch.allclose(a[:, :7], b[:, :7], atol=1e-5)
    assert not torch.allclose(a[:, 7:], b[:, 7:])


# --- positions ----------------------------------------------------------------------------------
def test_sinusoidal_matches_paper_formula():
    pe = sinusoidal(50, 16)
    pos, i = 7, 3
    assert math.isclose(pe[pos, 2 * i].item(), math.sin(pos / 10000 ** (2 * i / 16)), abs_tol=1e-6)
    assert math.isclose(pe[pos, 2 * i + 1].item(), math.cos(pos / 10000 ** (2 * i / 16)), abs_tol=1e-6)


def test_rope_depends_only_on_distance():
    torch.manual_seed(0)
    q, k = torch.randn(1, 1, 1, 8), torch.randn(1, 1, 1, 8)
    dot = lambda m, n: (apply_rope(q, m) * apply_rope(k, n)).sum().item()
    assert math.isclose(dot(3, 1), dot(10, 8), rel_tol=1e-4)   # both 2 apart
    assert torch.allclose(apply_rope(q, 5).norm(), q.norm())   # a rotation: length unchanged


# --- model --------------------------------------------------------------------------------------
def test_tied_weights_and_param_count():
    m, u = tiny(), tiny(tie_weights=False)
    assert m.head.weight is m.tok.weight
    assert u.n_params() - m.n_params() == 50 * 32


def test_initial_loss_is_uniform_guess():
    torch.manual_seed(0)
    _, loss = tiny()(torch.randint(50, (4, 32)), torch.randint(50, (4, 32)))
    assert abs(loss.item() - math.log(50)) < 0.3


def test_overfits_one_batch():
    torch.manual_seed(0)
    m = tiny()
    x = torch.randint(50, (4, 32))
    y = torch.roll(x, -1, dims=1)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    for _ in range(300):
        _, loss = m(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1


# --- generation ---------------------------------------------------------------------------------
@pytest.mark.parametrize("pos", ["sinusoidal", "learned", "rope"])
def test_kv_cache_matches_full_recompute(pos):
    torch.manual_seed(0)
    m = tiny(pos=pos)
    prompt = torch.randint(50, (2, 5))
    a = generate(m, prompt, 40, temperature=0, use_cache=True)     # 45 > block_size: exercises the reset
    b = generate(m, prompt, 20, temperature=0, use_cache=False)
    assert torch.equal(a[:, :25], b)
    assert a.shape == (2, 45)


def test_top_k_and_top_p():
    logits = torch.log(torch.tensor([[0.5, 0.3, 0.15, 0.05]]))
    assert torch.isinf(filter_logits(logits, top_k=2)[0, 2:]).all()
    kept = ~torch.isinf(filter_logits(logits, top_p=0.7))
    assert kept.tolist() == [[True, True, False, False]]               # 0.5 + 0.3 crosses 0.7


# --- schedule, baseline -------------------------------------------------------------------------
def test_noam_peaks_at_warmup():
    class A: schedule, d_model, warmup = "noam", 512, 4000
    lrs = [lr_at(s, A) for s in range(1, 20000, 100)]
    assert abs(range(1, 20000, 100)[lrs.index(max(lrs))] - 4000) <= 100
    assert math.isclose(max(lrs), 512 ** -0.5 * 4000 ** -0.5, rel_tol=0.02)


def test_ngram_beats_uniform():
    ids = CharTokenizer.train(TEXT).encode(TEXT)
    V = len(set(ids))
    assert NGram(3, V).fit(ids).perplexity(ids) < NGram(1, V).fit(ids).perplexity(ids) < V


# --- lesson 7: evaluation -----------------------------------------------------------------------
def test_bpc_of_uniform_model_is_log2_vocab(tmp_path):
    """An untrained model ~ uniform guessing: log2(V) bits per token = per char for a char tokenizer."""
    from safetensors.torch import save_model
    from tinyllm.evaluate import score_model

    t = CharTokenizer.train(TEXT)
    m = GPT(Config(vocab_size=t.vocab_size, block_size=16, d_model=32, n_layers=1, n_heads=4, d_ff=64,
                   dropout=0.0))
    torch.nn.init.zeros_(m.head.weight)                # all-zero logits: exactly uniform
    save_model(m, str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_text(__import__("json").dumps(m.cfg.to_dict()))
    t.save(tmp_path / "tokenizer.json")
    r = score_model(tmp_path, TEXT)
    assert r["tokens"] == len(TEXT)                    # every character scored once
    assert math.isclose(r["bpc"], math.log2(t.vocab_size), rel_tol=1e-4)


def test_ngram_bpc_matches_token_ppl_for_chars():
    from tinyllm.evaluate import score_ngram
    t = CharTokenizer.train(TEXT)
    r = score_ngram(1, t, TEXT, TEXT)
    assert math.isclose(r["bpc"], math.log2(r["token_ppl"]), rel_tol=1e-3)


# --- lesson 8: GPT-2 weights in our code --------------------------------------------------------
GPT2_FILE = __import__("pathlib").Path(__file__).resolve().parents[1] / "data" / "gpt2" / "model.safetensors"


@pytest.mark.skipif(not GPT2_FILE.exists(), reason="run `python -m tinyllm.gpt2` once to download GPT-2")
def test_gpt2_matches_huggingface():
    """Same weights into two implementations (ours, HF transformers): same logits, same greedy text."""
    transformers = pytest.importorskip("transformers")
    from safetensors.torch import load_file
    from tinyllm.gpt2 import from_hf_state

    sd = load_file(GPT2_FILE)
    ours = from_hf_state(sd)
    hf = transformers.GPT2LMHeadModel(transformers.GPT2Config()).eval()
    hf.transformer.load_state_dict(sd, strict=False)
    x = torch.tensor([[15496, 11, 314, 1101, 257, 3303, 2746, 11, 290, 3241, 318, 477, 345, 761]])
    with torch.no_grad():
        assert (ours(x)[0] - hf(x).logits).abs().max() < 1e-3
    assert torch.equal(generate(ours, x, 15, temperature=0),
                       hf.generate(x, max_new_tokens=15, do_sample=False, pad_token_id=50256))
