"""Train a tiny GPT. Appends one JSON line per run to results/runs.jsonl; weights go to models/<name>/.

  python -m tinyllm.train --name smoke --max-steps 20 --device cpu        # CPU smoke test
  python -m tinyllm.train --name l3-char --corpus shakespeare --device cuda
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
from safetensors.torch import save_model

from .data import get_batch, prepare
from .generate import generate
from .model import GPT, Config

ROOT = Path(__file__).resolve().parents[2]


def lr_at(step, args):
    if args.schedule == "noam":
        # paper, 5.3: d_model^-0.5 * min(step^-0.5, step * warmup^-1.5): linear warmup, then 1/sqrt decay
        s = max(step, 1)
        return args.d_model ** -0.5 * min(s ** -0.5, s * args.warmup ** -1.5)
    if step < args.warmup:                                   # cosine: the modern default
        return args.lr * (step + 1) / args.warmup
    t = (step - args.warmup) / max(1, args.max_steps - args.warmup)
    return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * min(t, 1.0)))


def pick_device(name):
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda but no GPU is visible (driver mismatch? reboot first)")
    return name


@torch.no_grad()
def evaluate(model, arrays, args, device, iters):
    model.eval()
    out, g = {}, torch.Generator().manual_seed(0)              # same windows every eval
    for split in ("train", "val"):
        losses = [model(*get_batch(arrays[split], args.batch_size, args.block_size, device, g))[1].item()
                  for _ in range(iters)]
        out[split] = sum(losses) / len(losses)
    model.train()
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--corpus", default="shakespeare", choices=["shakespeare", "tinystories"])
    p.add_argument("--tokenizer", default="char", choices=["char", "bpe"])
    p.add_argument("--vocab-size", type=int, default=4096, help="BPE only")
    p.add_argument("--max-chars", type=int, default=None, help="cap the train text (TinyStories is 1.9 GB)")
    p.add_argument("--block-size", type=int, default=256)
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--n-layers", type=int, default=4)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--d-ff", type=int, default=None, help="default 4 x d_model")
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--norm", default="pre", choices=["pre", "post"])
    p.add_argument("--pos", default="rope", choices=["sinusoidal", "learned", "rope"])
    p.add_argument("--no-tie", action="store_true")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--grad-accum", type=int, default=1,
                   help="split each batch into this many pieces (same maths, less GPU memory)")
    p.add_argument("--max-steps", type=int, default=5000)
    p.add_argument("--schedule", default="cosine", choices=["cosine", "noam"])
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--min-lr", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--eval-iters", type=int, default=50)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--amp", action="store_true", help="fp16 autocast (GTX 1660 has no bf16)")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--keep-best", action="store_true",
                   help="save the weights from the eval step with the lowest val loss, not the last step")
    args = p.parse_args(argv)

    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    tok, arrays = prepare(args.corpus, args.tokenizer, args.vocab_size, args.max_chars)
    cfg = Config(vocab_size=tok.vocab_size, block_size=args.block_size, d_model=args.d_model,
                 n_layers=args.n_layers, n_heads=args.n_heads, d_ff=args.d_ff or 4 * args.d_model,
                 dropout=args.dropout, norm=args.norm, pos=args.pos, tie_weights=not args.no_tie)
    model = GPT(cfg).to(device)
    print(f"{model.n_params() / 1e6:.2f}M params | {len(arrays['train']):,} train tokens | {device}")

    # weight decay on matrices only, not on biases / LayerNorm gains
    decay = [q for q in model.parameters() if q.dim() >= 2]
    no_decay = [q for q in model.parameters() if q.dim() < 2]
    betas = (0.9, 0.98) if args.schedule == "noam" else (0.9, 0.95)   # paper used beta2 = 0.98
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=lr_at(0, args), betas=betas)
    scaler = torch.amp.GradScaler(enabled=args.amp and device == "cuda")
    g = torch.Generator().manual_seed(args.seed)

    history, t0, best = [], time.time(), None
    for step in range(args.max_steps + 1):
        if step % args.eval_every == 0 or step == args.max_steps:
            ev = evaluate(model, arrays, args, device, args.eval_iters)
            history.append({"step": step, **ev, "secs": round(time.time() - t0, 1)})
            print(f"step {step:6d}  train {ev['train']:.4f}  val {ev['val']:.4f}  ppl {math.exp(ev['val']):.2f}")
            if args.keep_best and (best is None or ev["val"] < best["val"]):
                best = {"step": step, "val": ev["val"],
                        "state": {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}}
        if step == args.max_steps:
            break
        for grp in opt.param_groups:
            grp["lr"] = lr_at(step, args)
        x, y = get_batch(arrays["train"], args.batch_size, args.block_size, device, g)
        opt.zero_grad(set_to_none=True)
        for xc, yc in zip(x.chunk(args.grad_accum), y.chunk(args.grad_accum)):
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=args.amp and device == "cuda"):
                _, loss = model(xc, yc)
            scaler.scale(loss / args.grad_accum).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(opt)
        scaler.update()

    if best is not None:
        model.load_state_dict(best["state"])
        print(f"keeping step {best['step']} (val {best['val']:.4f})")
    out = ROOT / "models" / args.name
    out.mkdir(parents=True, exist_ok=True)
    save_model(model, str(out / "model.safetensors"))       # safetensors, not pickle
    (out / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
    tok.save(out / "tokenizer.json")
    prompt = torch.tensor([tok.encode("\n")], device=device)
    sample = tok.decode(generate(model, prompt, 300, temperature=0.8, top_k=50)[0].tolist())
    print("--- sample ---\n" + sample)

    rec = {"name": args.name, "args": vars(args), "params": model.n_params(), "device": device,
           "final": history[-1], "history": history, "sample": sample,
           "kept_step": best["step"] if best else args.max_steps}
    (ROOT / "results").mkdir(exist_ok=True)
    with open(ROOT / "results" / "runs.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
