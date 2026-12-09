
## Found 2026-10-21 (first GPU run)

- [ ] `--amp` (fp16 autocast) is ~3x SLOWER than fp32 on the GTX 1660 (no tensor cores): 0.78 vs 0.27 s/step
  with the GPU to itself (2026-10-22). train_gpu.sh keeps --amp so it reproduces the 2026-10-21 runs; drop it
  for new runs on this card (rerun_shakespeare.sh is fp32). 12M run with --amp + --grad-accum 4 took 7.5 h.
- [x] Re-run lessons 3-4 keeping best-val weights (`--keep-best`), 3 seeds, fp32: done 2026-10-22, 7 h
  All 7 recipes 2.14-2.18 bpc (4-gram 2.57); every paired 95% CI vs modern includes 0. README table.
- [x] TinyStories + scaling done 2026-10-22 (0.81 / 0.65 / 0.59 bpc); 12M needed --grad-accum 4 because
  other apps hold ~2 GB of the GPU (two OOMs: 2026-10-21 19:50 and 22:00).
- [x] Char runs overfit: best val around step 2,000 (1.49), val 1.68 at step 5,000, and the step-5,000 weights
  are what gets saved. Keep the best-val weights (or report best val alongside final) before comparing ablations.

## 2026-12-08 (RTX 5060 Ti 16 GB)

- [x] Lesson 6b (DONE 2026-12-08: 27.3M 0.556 bpc, 88.2M 0.530; README + figure updated; blog.md table not yet): `scripts/scale_up_gpu.sh` adds l6-d512-L8 (~25M) and l6-d768-L12 (88M) at the same 164M-token
  budget (queued in night-queue). Chinchilla's ~20 tokens/param puts the optimum near 8M, so expect shrinking gains.
  Then add both rows to the README scaling table + figure (scripts/blog_figures.py).
