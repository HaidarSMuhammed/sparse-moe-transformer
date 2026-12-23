"""Rebuild every figure from results/. The routing pictures need moe-8.pt from record.py."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

from moelm import LM, Config, style

HUE = LinearSegmentedColormap.from_list("load", ["#161b22", "#1f4e85", style.BLUE, "#b9dbff"])
SPAN = 64          # characters visible at once in the animation


@torch.no_grad()
def routing(model, ids):
    """Share of every token's output given to each expert: (layers, tokens, experts)."""
    model.eval()
    ctx, seen = model.c.ctx, [[] for _ in model.moe_layers()]
    hooks = []
    for store, m in zip(seen, model.moe_layers()):
        def keep(mod, inp, _, store=store):
            w, i = mod.gate(inp[0].reshape(-1, inp[0].size(-1))).softmax(-1).topk(mod.k, -1)
            store.append(torch.zeros(len(w), len(mod.experts)).scatter_(1, i, w / w.sum(-1, keepdim=True)))
        hooks.append(m.register_forward_hook(keep))
    n = len(ids) // ctx
    for part in ids[:n * ctx].view(n, ctx).split(64):
        model(part)
    for h in hooks:
        h.remove()
    return torch.stack([torch.cat(s) for s in seen]).numpy()


def hero(weights, text, out):
    layers, n, experts = weights.shape
    used = weights > 0
    fig = plt.figure(figsize=(9.6, 6.0), dpi=200)
    fig.text(0.03, 0.945, "Which experts read which character?", fontsize=17, weight="bold")
    fig.text(0.03, 0.905, f"Each character activates 2 of {experts} experts in every layer. Brighter: larger share of the output.",
             fontsize=10, color=style.MUTED)
    fig.text(0.815, 0.862, "share of traffic so far", fontsize=9, color=style.MUTED)
    strip = fig.add_axes([0.085, 0.845, 0.70, 0.045])
    strip.set(xlim=(0, SPAN), ylim=(0, 1))
    strip.axis("off")
    letters = [strip.text(i + 0.5, 0.5, "", ha="center", va="center", family="DejaVu Sans Mono", fontsize=9.5)
               for i in range(SPAN)]
    images, bars = [], []
    height = 0.80 / layers
    for k in range(layers):
        y = 0.835 - height * (k + 1) + 0.018
        ax = fig.add_axes([0.085, y, 0.70, height - 0.024])
        images.append(ax.imshow(np.zeros((experts, SPAN)), cmap=HUE, vmin=0, vmax=1, aspect="auto",
                                extent=(0, SPAN, experts, 0), interpolation="nearest"))
        ax.set(xticks=[], yticks=[])
        ax.set_yticks(range(1, experts), minor=True)
        ax.grid(False)
        ax.grid(which="minor", axis="y", color=style.BG, lw=1.2)
        ax.tick_params(which="minor", length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        fig.text(0.075, y + (height - 0.024) / 2, f"layer {k + 1}", ha="right", va="center", fontsize=10)
        side = fig.add_axes([0.815, y, 0.155, height - 0.024])
        side.set(xlim=(0, 0.5), ylim=(experts, 0), xticks=[], yticks=[])
        side.grid(False)
        for s in side.spines.values():
            s.set_visible(False)
        bars.append(side.barh(np.arange(experts) + 0.5, np.zeros(experts), 0.62, color=style.BLUE))
        side.axvline(1 / experts, color=style.TEXT, lw=0.8, ls=(0, (3, 3)))
    fig.text(0.815, 0.012, f"dashed: equal share, {100 / experts:.1f} %", fontsize=8.5, color=style.MUTED)
    fig.text(0.085, 0.012, "Opening of the held-out test text; rows inside a layer are its experts.",
             fontsize=8.5, color=style.MUTED)

    frames = []
    for t in range(1, n + 1):
        lo = max(0, t - SPAN)
        for i, letter in enumerate(letters):
            c = text[lo + i] if lo + i < t else ""
            letter.set_text("↵" if c == "\n" else c)
            letter.set_color(style.TEXT if lo + i == t - 1 else style.MUTED)
        for k in range(layers):
            grid = np.zeros((experts, SPAN))
            grid[:, :t - lo] = weights[k, lo:t].T
            images[k].set_data(grid)
            for b, v in zip(bars[k], used[k, :t].mean(0) / used[k, 0].sum()):
                b.set_width(v)
        fig.canvas.draw()
        im = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        frames.append(im.resize((im.width // 2, im.height // 2), Image.LANCZOS))
    fig.savefig(out / "hero.png", dpi=200)
    plt.close(fig)
    palette = frames[-1].quantize(128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    q = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    q[0].save(out / "hero.gif", save_all=True, append_images=q[1:], duration=[80] * (len(q) - 1) + [2000],
              loop=0, optimize=True)


def heat(ax, values, limit):
    ax.imshow(values, cmap=HUE, vmin=0, vmax=limit, aspect="auto")
    ax.grid(False)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    for (i, j), v in np.ndenumerate(values):
        ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=9,
                color=style.BG if v > 0.6 * limit else style.TEXT)


def specialisation(weights, text, out):
    """How the two slots of each kind of character are spread over the experts, in %."""
    kinds = {"vowel": lambda c: c in "aeiou", "consonant": lambda c: c.islower() and c not in "aeiou",
             "capital": str.isupper, "space": lambda c: c == " ", "newline": lambda c: c == "\n",
             "punctuation": lambda c: not c.isalnum() and not c.isspace()}
    masks = [np.array([f(c) for c in text[:weights.shape[1]]]) for f in kinds.values()]
    fig, ax = plt.subplots(1, len(weights), figsize=(14, 3.6), sharey=True)
    for k, a in enumerate(ax):
        used = weights[k] > 0
        heat(a, np.stack([100 * used[m].mean(0) / used[0].sum() for m in masks]), 50)
        a.set(title=f"Layer {k + 1}", xlabel="expert", xticks=range(used.shape[1]))
    ax[0].set_yticks(range(len(kinds)), list(kinds))
    ax[0].tick_params(axis="y", colors=style.TEXT)
    fig.tight_layout()
    fig.savefig(out / "specialisation.png", dpi=150)
    plt.close(fig)


def comparison(res, out):
    looks = {"dense": (style.ORANGE, "-"), "moe-8": (style.BLUE, "-"), "moe-8-no-balance": (style.GREY, "--")}
    fig, ax = plt.subplots(1, 3, figsize=(14, 4), width_ratios=[1.3, 1, 1])
    for n, r in res.items():
        ax[0].plot(*zip(*r["curve"]), color=looks[n][0], ls=looks[n][1], label=n)
    ax[0].set(xlabel="step", title="Validation loss, nats per character")
    ax[0].legend()
    for a, n in zip(ax[1:], ("moe-8", "moe-8-no-balance")):
        load = 100 * np.array(res[n]["expert_load"])
        heat(a, load, 40)
        a.set(title=f"{n}: % of traffic", xlabel="expert", xticks=range(load.shape[1]))
        a.set_yticks(range(len(load)), [f"layer {i + 1}" for i in range(len(load))])
    fig.tight_layout(w_pad=2)
    fig.savefig(out / "comparison.png", dpi=150)
    plt.close(fig)


def build(out=Path("results"), weights=Path("results/moe-8.pt")):
    from train import load_data
    style.use()
    comparison(json.loads(Path("results/metrics.json").read_text()), out)
    if not weights.exists():
        return
    chars, splits = load_data()
    model = LM(Config(vocab=len(chars), experts=8))
    model.load_state_dict({k: v.float() for k, v in torch.load(weights).items()})
    text = "".join(chars[i] for i in splits["test"].tolist())
    hero(routing(model, splits["test"][:model.c.ctx]), text, out)
    specialisation(routing(model, splits["test"]), text, out)


if __name__ == "__main__":
    build()
