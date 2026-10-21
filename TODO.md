
## Found 2026-10-21 (first GPU run)

- [ ] `--amp` (fp16 autocast) is ~3x SLOWER than fp32 on the GTX 1660 (1.59 vs 0.50 s/step, measured while
  sharing the GPU; no tensor cores). The 2026-10-21 run kept --amp for consistency (Willie: let it finish).
  Drop --amp from train_gpu.sh for future runs on this card.
- [ ] Char runs overfit: best val around step 2,000 (1.49), val 1.68 at step 5,000, and the step-5,000 weights
  are what gets saved. Keep the best-val weights (or report best val alongside final) before comparing ablations.
