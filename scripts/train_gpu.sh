#!/usr/bin/env bash
# Held until the GPU works (Willie, 2026-10-16: GPU work waits, no long CPU runs).
# GTX 1660, 6 GB, Turing: fp16 autocast (--amp), no bf16. --device cuda stops if the GPU is missing.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
T="$PY -m tinyllm.train --device cuda --amp"
$PY -m pytest -q

# Lesson 3: first real model, char-level TinyShakespeare (~3.2M params, 5k steps)
$PY -m tinyllm.baseline --corpus shakespeare --tokenizer char --n 1 2 3 4 5
$T --name l3-char-modern

# Lesson 4: the 2017 paper vs today. Same size and steps; one switch at a time, then all of the paper's.
$T --name l4-paper     --norm post --pos sinusoidal --schedule noam --warmup 400
$T --name l4-postln    --norm post
$T --name l4-sinusoid  --pos sinusoidal
$T --name l4-learned   --pos learned
$T --name l4-noam      --schedule noam --warmup 400
$T --name l4-untied    --no-tie

# Lesson 5: BPE on TinyStories (first 200M chars of train; full valid). Writes stories, not soup.
$PY -m tinyllm.baseline --corpus tinystories --tokenizer bpe --vocab-size 4096 --max-chars 200000000 --n 1 2 3
TS="--corpus tinystories --tokenizer bpe --vocab-size 4096 --max-chars 200000000 --block-size 256"
# Lesson 6: scaling, model size at a fixed token budget (64 x 256 x 10k = 164M tokens per run)
$T --name l6-d128-L2 $TS --d-model 128 --n-layers 2 --n-heads 4 --max-steps 10000 --eval-every 1000
$T --name l6-d256-L4 $TS --d-model 256 --n-layers 4 --n-heads 4 --max-steps 10000 --eval-every 1000
$T --name l6-d384-L6 $TS --d-model 384 --n-layers 6 --n-heads 6 --max-steps 10000 --eval-every 1000 --grad-accum 4   # fits beside other GPU apps

# Lesson 7: everything on one ruler (bits per character, whole held-out text) + n-gram baselines
$PY -m tinyllm.evaluate models/l3-char-modern models/l4-* --ngram 3 4 5 --device cuda
$PY -m tinyllm.evaluate models/l6-* --ngram 2 3 --device cuda
# Rebuild the walkthrough so section 10 shows these runs
$PY notebooks/_build.py
