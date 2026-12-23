"""Train dense and sparse variants with matched active compute and compare them."""
import argparse
import json
import math
import time
import urllib.request
from pathlib import Path

import torch

import visualise
from moelm import LM, Config

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
OUT = Path("results")


def load_data():
    path = Path("data/input.txt")
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(URL, path)
    text = path.read_text(encoding="utf-8")
    chars = sorted(set(text))
    ids = torch.tensor([chars.index(c) for c in text])
    a, b = int(0.8 * len(ids)), int(0.9 * len(ids))
    return chars, {"train": ids[:a], "val": ids[a:b], "test": ids[b:]}


def batch(data, ctx, bs, gen):
    i = torch.randint(len(data) - ctx - 1, (bs,), generator=gen)
    x = torch.stack([data[j:j + ctx + 1] for j in i])
    return x[:, :-1], x[:, 1:]


@torch.no_grad()
def evaluate(model, data, bs=64):
    """Loss over the whole split in non-overlapping windows, plus expert load."""
    model.eval()
    ctx = model.c.ctx
    n = (len(data) - 1) // ctx
    x, y = data[:n * ctx].view(n, ctx), data[1:n * ctx + 1].view(n, ctx)
    total, loads = 0.0, []
    for i in range(0, n, bs):
        total += model(x[i:i + bs], y[i:i + bs])[1].item() * len(x[i:i + bs])
        if model.moe_layers():
            loads.append(torch.stack([m.load for m in model.moe_layers()]))
    model.train()
    return total / n, (torch.stack(loads).mean(0) if loads else None)


def run(name, cfg, splits, steps, bs, seed):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = LM(cfg)
    decay = [p for p in model.parameters() if p.dim() > 1]
    rest = [p for p in model.parameters() if p.dim() <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                             {"params": rest, "weight_decay": 0.0}], lr=1e-3, betas=(0.9, 0.95))
    lr = lambda s: min(1, (s + 1) / 100) * (0.1 + 0.45 * (1 + math.cos(math.pi * s / steps)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr)
    best, best_state, curve, t0 = 1e9, None, [], time.time()
    for s in range(1, steps + 1):
        _, loss = model(*batch(splits["train"], cfg.ctx, bs, gen))
        opt.zero_grad()
        (loss + model.aux_loss()).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if s % 250 == 0 or s == steps:
            val, _ = evaluate(model, splits["val"])
            curve.append((s, val))
            print(f"{name:18s} {s:5d} train {loss.item():.3f} val {val:.3f} {time.time()-t0:.0f}s", flush=True)
            if val < best:
                best = val
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    test, load = evaluate(model, splits["test"])
    total = sum(p.numel() for p in model.parameters())
    idle = sum(sum(p.numel() for p in m.experts.parameters()) * (1 - m.k / len(m.experts))
               for m in model.moe_layers())
    row = {"params": total, "active_params": int(total - idle), "val_loss": best, "test_loss": test,
           "test_bits_per_char": test / math.log(2), "train_seconds": time.time() - t0, "curve": curve}
    if load is not None:
        row["expert_load"] = load.tolist()
    return model, row


def cache_speed(model, n=120):
    prompt = torch.zeros(1, 4, dtype=torch.long)
    res = {}
    for flag in (False, True):
        t = time.time()
        for _ in range(3):
            model.generate(prompt, n, 0, use_cache=flag)
        res["cached" if flag else "uncached"] = 3 * n / (time.time() - t)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    chars, splits = load_data()
    variants = {
        "dense": Config(vocab=len(chars)),
        "moe-8": Config(vocab=len(chars), experts=8),
        "moe-8-no-balance": Config(vocab=len(chars), experts=8, balance=0.0),
    }
    res = {}
    for name, cfg in variants.items():
        model, res[name] = run(name, cfg, splits, a.steps, a.batch, a.seed)
        if name == "moe-8":
            res[name]["tokens_per_second"] = cache_speed(model)
            stoi = {c: i for i, c in enumerate(chars)}
            out = model.generate(torch.tensor([[stoi[c] for c in "ROMEO:"]]), 120)
            (OUT / "sample.txt").write_text("".join(chars[i] for i in out[0]), encoding="utf-8")
    (OUT / "metrics.json").write_text(json.dumps(res, indent=2))
    visualise.build()


if __name__ == "__main__":
    main()
