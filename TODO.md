
## Found 2026-10-21 (first GPU run)

- [ ] `--amp` (fp16 autocast) is ~3x SLOWER than fp32 on the GTX 1660 (1.59 vs 0.50 s/step, measured while
  sharing the GPU; no tensor cores). The 2026-10-21 run kept --amp for consistency (Willie: let it finish).
  Drop --amp from train_gpu.sh for future runs on this card. (12M run with --amp + --grad-accum 4: 7.5 h.)
- [ ] Re-run lessons 3-4 keeping best-val weights, several seeds, fp32 (~40 min per 5k-step run at 0.50 s/step).
  Results 2026-10-22: best val 1.47-1.51 at steps 1.5k-2.5k for all 7; README table.
- [x] TinyStories + scaling done 2026-10-22 (0.81 / 0.65 / 0.59 bpc); 12M needed --grad-accum 4 because
  other apps hold ~2 GB of the GPU (two OOMs: 2026-10-21 19:50 and 22:00).
- [ ] Char runs overfit: best val around step 2,000 (1.49), val 1.68 at step 5,000, and the step-5,000 weights
  are what gets saved. Keep the best-val weights (or report best val alongside final) before comparing ablations.
