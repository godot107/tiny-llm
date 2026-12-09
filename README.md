# tiny-llm: a small language model built from "Attention Is All You Need"

A **language model** does one thing: given some text, guess the next piece of it. Do that over and
over and it writes. ChatGPT, Claude and Llama are huge versions of the same idea, and nearly all of
them are built on the **transformer**, from the 2017 Google paper *Attention Is All You Need*.

This project builds one from scratch, small enough to train on a home graphics card,
with every piece written by hand and tested:

- **Tokenizer**: turns text into numbers. One number per character, or *byte-pair encoding*, which
  learns that "the" is common enough to deserve its own number.
- **Attention**: the core trick. Each word looks back at every earlier word and decides which ones
  matter for guessing what comes next ("it" looks back at "the cat").
- **The model**: attention + a small neural network, stacked a few times.
- **Generation**: turning the model's probabilities into text, with knobs for how adventurous it is.

Then it asks honest questions: does it beat a simple word-counting baseline? Which of the 2017 paper's
choices still matter, and which did later models replace? How does quality grow with model size?

**The proof it works:** OpenAI's real GPT-2 (124 million parameters) loads into this code unchanged and
gives the same answers as the standard Hugging Face version, to within 0.00006 on scores up to 185.

- Walkthrough with pictures, runs on a laptop CPU: [notebooks/walkthrough.ipynb](notebooks/walkthrough.ipynb)
- Lessons, status and decisions: [docs/PLAN.md](docs/PLAN.md)
- Blog draft, the story in plain language: [blog.md](blog.md)

## Run

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt && .venv/bin/pip install -e .
.venv/bin/pytest -q                                                    # 23 checks (the GPT-2 one needs `python -m tinyllm.gpt2` once)
.venv/bin/python -m tinyllm.train --name try --max-steps 200 --device cpu --d-model 64 --n-layers 2
scripts/train_gpu.sh                                                   # all the real runs
```

## What we found (2026-10-22, GTX 1660)

Every model is scored in **bits per character** on the whole held-out text (lower is better). This is
the one ruler that works across tokenizers: it measures how surprised the model is, per letter.

**Writing children's stories (TinyStories, lesson 5-6).** Bigger is better, with diminishing returns.

| Model | Size | Bits per character | Training time |
|---|---|---|---|
| Word-pair counting (2-gram) | | 1.32 | seconds |
| Three-word counting (3-gram) | | 1.23 | seconds |
| Transformer, 2 layers | 0.9M | 0.81 | 43 min |
| Transformer, 4 layers | 4.2M | 0.65 | 2.6 h |
| Transformer, 6 layers | 12.2M | 0.59 | 7.5 h |
| Transformer, 8 layers (2026-12-08) | 27.3M | 0.56 | ~25 min* |
| Transformer, 12 layers (2026-12-08) | 88.2M | **0.53** | ~1.5 h* |

- Even the smallest transformer beats counting by a wide margin, and the 12M model writes stories
  that hang together ("Lily ran to her neighbor's house and knocked on her door...").
- Each step up costs about 3-4x more parameters for a smaller gain (-0.16, then -0.06 bits). Part of
  that is the fixed budget: every model saw the same 164M tokens, and the largest was still improving
  when it stopped, so it is under-trained relative to its size.
- Two bigger models later (same 164M tokens) keep the pattern: 7x the parameters of the 12M model buys
  only 0.06 bits more (0.59 → 0.53). At ~20 tokens per parameter the budget suits a ~8M model, so the
  88M one sees under 2 tokens per parameter: the extra size is mostly wasted without more data.
  *Trained on the newer RTX 5060 Ti with mixed precision, so times aren't comparable to the rows above.

**Shakespeare, one character at a time (lessons 3-4): the paper's choices don't matter here, stopping
on time does.** Seven versions of the same 3.2M-parameter model: today's recipe, the 2017 paper's, and
today's with one of the paper's choices swapped back in. Each trained 3 times (different random seeds),
keeping the weights from its best validation check.

| Recipe | Bits per char (mean of 3) | vs modern (95% range) | Best step |
|---|---|---|---|
| ...modern, but sinusoidal positions (paper's) | 2.139 | -0.024 (-0.061 to +0.014) | 2,500-3,000 |
| The 2017 paper's recipe | 2.141 | -0.022 (-0.073 to +0.029) | 1,500-2,000 |
| ...modern, but untied input/output weights | 2.157 | -0.005 (-0.048 to +0.038) | 1,500 |
| ...modern, but learned positions | 2.161 | -0.002 (-0.017 to +0.014) | 2,000-2,500 |
| **Modern recipe** (pre-LN, RoPE, cosine, tied) | 2.162 | | 1,500 |
| ...modern, but post-LN (paper's) | 2.166 | +0.004 (-0.049 to +0.056) | 2,000 |
| ...modern, but Noam schedule (paper's) | 2.181 | +0.018 (-0.039 to +0.075) | 1,000-1,500 |
| 4-gram counting baseline | 2.574 | | |

- **Every transformer beats counting clearly**: about 2.16 vs 2.57 bits per character, 16% fewer.
- **No recipe measurably beats another.** All seven sit within 0.04 bits, and every comparison's 95%
  range includes zero. The modern choices (pre-LN, RoPE, cosine schedule) were adopted for stability
  and for much bigger models trained much longer; at 3M parameters and 1M characters they make no
  detectable difference.
- **What does matter is when you stop.** The training text is only 1M characters and 5,000 steps shows
  it to the model about 80 times. Every run hit its best score at step 1,000-3,000, then memorised:
  training loss kept falling while held-out loss rose. In a first run that saved the step-5,000 weights
  instead, the modern recipe scored 2.54, no better than the 4-gram, and the recipes spread from 2.18 to
  2.68: that spread measured how fast each one memorises (Noam and untied weights fastest, sinusoidal
  positions slowest), not how good it is.
- Caveat: the best step is picked on a sample of the same held-out text that is then scored, which
  flatters every model a little (equally, so comparisons stand). Three seeds detect gaps of about
  0.05 bits, not smaller.

Status: all lessons built and run (GPU, 2026-10-21/22). MIT license.
