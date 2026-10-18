# tiny-llm

A small GPT built from "Attention Is All You Need" (Trello card: see memory). Decoder-only, every piece
hand-written and tested against a reference. Scaffolded 2026-10-18.

## Run

```bash
source .venv/bin/activate        # own venv: pip install -r requirements-dev.txt && pip install -e .
pytest -q                        # 23 tests: attention vs PyTorch, causal mask, KV-cache, RoPE, bpc, GPT-2 vs HF ...
python -m tinyllm.train --name X [--corpus tinystories --tokenizer bpe] [--norm post --pos sinusoidal --schedule noam]
python -m tinyllm.baseline --corpus shakespeare --n 1 2 3 4 5
python -m tinyllm.evaluate models/A models/B --ngram 3 4   # bits per char on the whole val text
python -m tinyllm.gpt2 "prompt"  # GPT-2 small in our code (548 MB into data/gpt2/)
python notebooks/_build.py       # rebuild + execute the walkthrough (~40 s CPU)
scripts/train_gpu.sh             # lessons 3-7, held until the GPU works
```

## Key decisions

- **Hold:** no long CPU training (GPU hold, 2026-10-16). CPU = smoke tests only (`--max-steps 30`, d_model 64).
- Lessons, status, design decisions: docs/PLAN.md.
- Paper choices are flags on one model (`--norm post`, `--pos sinusoidal|learned|rope`, `--schedule noam`,
  `--no-tie`), so each ablation differs by one switch.
- `data/` holds downloads + tokenized uint16 `.bin` caches (gitignored); `models/<name>/` = safetensors +
  config.json + tokenizer.json (gitignored); `results/runs.jsonl` = one line per run with loss history + sample.
- Perplexity per token isn't comparable across tokenizers; lesson 7 converts to bits per character.
- Lesson 8 = GPT-2 weight loading (chosen 2026-10-18; encoder-decoder is optional lesson 9). HF Conv1D weights are (in, out): transpose.
- Docs for a general audience; the notebook's prose quotes numbers, so re-read it after any rerun.
