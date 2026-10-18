# tiny-llm: a small language model built from "Attention Is All You Need"

A **language model** does one thing: given some text, guess the next piece of it. Do that over and
over and it writes. ChatGPT, Claude and Llama are huge versions of the same idea, and nearly all of
them are built on the **transformer**, from the 2017 Google paper *Attention Is All You Need*.

This project builds one from scratch, small enough to train on a home graphics card in under an hour,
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

Status: code, GPT-2 check and walkthrough done 2026-10-18; the training runs (lessons 3-6) wait for the GPU. MIT license.
