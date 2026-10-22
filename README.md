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
| Transformer, 6 layers | 12.2M | **0.59** | 7.5 h |

- Even the smallest transformer beats counting by a wide margin, and the 12M model writes stories
  that hang together ("Lily ran to her neighbor's house and knocked on her door...").
- Each step up costs about 3-4x more parameters for a smaller gain (-0.16, then -0.06 bits). Part of
  that is the fixed budget: every model saw the same 164M tokens, and the largest was still improving
  when it stopped, so it is under-trained relative to its size.

**Shakespeare, one character at a time (lessons 3-4): a lesson in overfitting.** The training text is
only 1M characters, and 5,000 steps shows it to the model about 80 times. Every run reached its best
validation score around step 1,500-2,500, then started memorising: training loss kept falling while
held-out loss rose. The saved weights are from step 5,000, so:

| Model (all 3.2M params) | Best held-out loss (step) | Held-out loss at the end | Bits per char at the end |
|---|---|---|---|
| Modern recipe (pre-LN, RoPE, cosine, tied) | 1.500 (1,500) | 1.761 | 2.54 |
| The 2017 paper's recipe | 1.491 (2,000) | 1.680 | 2.43 |
| ...modern, but sinusoidal positions | **1.472** (2,500) | 1.507 | **2.18** |
| ...modern, but learned positions | 1.496 (2,000) | 1.574 | 2.27 |
| ...modern, but post-LN | 1.511 (2,000) | 1.627 | 2.35 |
| ...modern, but untied weights | 1.485 (1,500) | 1.777 | 2.57 |
| ...modern, but Noam schedule | 1.508 (1,500) | 1.848 | 2.68 |
| 4-gram counting baseline | | | 2.57 |

- At their best, all seven are within 0.04 of each other: one seed each, so **no recipe clearly wins**.
  At its best the modern model would score roughly 2.2 bits per character, well under the 4-gram's 2.57.
- The end-of-run column mostly measures **how fast each one memorises**. The modern model, kept
  training too long, ends up no better than the 4-gram. Untied weights (more free parameters) and
  the Noam schedule (higher learning rate late in training) memorise fastest.
- Fix, not yet run: keep the weights from the best validation step (or stop near step 2,000), then
  compare recipes over several seeds.

Status: all lessons built; GPU runs done 2026-10-22 (lessons 3-6 above). Shakespeare comparison to be
re-run with best-step weights. MIT license.
