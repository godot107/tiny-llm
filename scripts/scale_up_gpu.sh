#!/bin/bash
# Lesson 6b (RTX 5060 Ti 16 GB, 2026-12-08): extend the scaling curve past 12M parameters at the SAME token budget
# (64 x 256 x 10k = 164M tokens). Chinchilla's ~20 tokens/parameter puts the compute-optimal size near 8M here,
# so the question is how much a 2x / 7x bigger model still buys when the data is fixed.
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
T="$PY -m tinyllm.train --device cuda --amp"
TS="--corpus tinystories --tokenizer bpe --vocab-size 4096 --max-chars 200000000 --block-size 256"
[ -f models/l6-d512-L8/config.json ]  || $T --name l6-d512-L8  $TS --d-model 512 --n-layers 8  --n-heads 8  --max-steps 10000 --eval-every 1000
[ -f models/l6-d768-L12/config.json ] || $T --name l6-d768-L12 $TS --d-model 768 --n-layers 12 --n-heads 12 --max-steps 10000 --eval-every 1000 --grad-accum 2
$PY -m tinyllm.evaluate models/l6-d512-L8 models/l6-d768-L12 --device cuda
