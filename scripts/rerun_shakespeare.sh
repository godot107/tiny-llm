#!/bin/bash
# Lessons 3-4 re-run (2026-10-22). The first run saved step-5,000 weights, but every recipe overfits
# after ~2,000 steps, so its scores measured memorisation. Here: keep the best-val weights, 3 seeds,
# fp32 (0.27 s/step on the GTX 1660 vs 0.78 with --amp). Same 5,000-step schedule as before.
# Resumable: a run whose weights already exist is skipped. ~23 min per run, 21 runs.
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
T="$PY -m tinyllm.train --device cuda --keep-best"

declare -A RECIPE=(
  [modern]=""
  [paper]="--norm post --pos sinusoidal --schedule noam --warmup 400"
  [postln]="--norm post"
  [sinusoid]="--pos sinusoidal"
  [learned]="--pos learned"
  [noam]="--schedule noam --warmup 400"
  [untied]="--no-tie"
)
for seed in 1 2 3; do                       # seed outer: each finished seed is a complete comparison
  for r in modern paper postln sinusoid learned noam untied; do
    name="sh-$r-s$seed"
    [ -f "models/$name/model.safetensors" ] && { echo "skip $name"; continue; }
    $T --name "$name" --seed "$seed" ${RECIPE[$r]}
  done
done

$PY -m tinyllm.evaluate models/sh-* --ngram 4 --device cuda
