"""Decoder-only transformer with RoPE, grouped-query attention, SwiGLU and sparse MoE."""
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab: int = 65
    dim: int = 192
    layers: int = 4
    heads: int = 6
    kv_heads: int = 2
    hidden: int = 512          # SwiGLU width of the dense FFN
    ctx: int = 128
    dropout: float = 0.1
    experts: int = 0           # 0 = dense FFN
    top_k: int = 2
    balance: float = 0.01      # weight of the load-balancing loss


def rope_table(head_dim, ctx, base=10000.0):
    freq = base ** (-torch.arange(0, head_dim, 2).float() / head_dim)
    angle = torch.outer(torch.arange(ctx).float(), freq)
    return torch.polar(torch.ones_like(angle), angle)


def apply_rope(x, table):
    # x: (B, H, T, D)
    z = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    return torch.view_as_real(z * table).flatten(-2).type_as(x)


class Attention(nn.Module):
    """Grouped-query attention: several query heads share one key/value head."""

    def __init__(self, c: Config):
        super().__init__()
        assert c.heads % c.kv_heads == 0
        self.h, self.kv, self.d = c.heads, c.kv_heads, c.dim // c.heads
        self.q = nn.Linear(c.dim, self.h * self.d, bias=False)
        self.k = nn.Linear(c.dim, self.kv * self.d, bias=False)
        self.v = nn.Linear(c.dim, self.kv * self.d, bias=False)
        self.out = nn.Linear(c.dim, c.dim, bias=False)
        self.p = c.dropout

    def forward(self, x, rope, cache=None):
        B, T, _ = x.shape
        q = self.q(x).view(B, T, self.h, self.d).transpose(1, 2)
        k = self.k(x).view(B, T, self.kv, self.d).transpose(1, 2)
        v = self.v(x).view(B, T, self.kv, self.d).transpose(1, 2)
        q, k = apply_rope(q, rope), apply_rope(k, rope)
        if cache is not None:
            if cache:
                k = torch.cat([cache["k"], k], 2)
                v = torch.cat([cache["v"], v], 2)
            cache["k"], cache["v"] = k, v
        rep = self.h // self.kv
        k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
        # With a cache we feed either the whole prompt (causal) or a single token (no mask).
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=T > 1, dropout_p=self.p if self.training else 0.0)
        return self.out(y.transpose(1, 2).reshape(B, T, -1))


class SwiGLU(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.w = nn.Linear(dim, 2 * hidden, bias=False)
        self.o = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        a, b = self.w(x).chunk(2, -1)
        return self.o(F.silu(a) * b)


class MoE(nn.Module):
    """Top-k routed experts. Each expert is hidden/top_k wide, so the active compute
    per token matches the dense FFN while total capacity grows with the expert count."""

    def __init__(self, c: Config):
        super().__init__()
        self.k = c.top_k
        self.gate = nn.Linear(c.dim, c.experts, bias=False)
        self.experts = nn.ModuleList(SwiGLU(c.dim, c.hidden // c.top_k) for _ in range(c.experts))
        self.aux = torch.tensor(0.0)
        self.load = None

    def forward(self, x):
        flat = x.reshape(-1, x.size(-1))
        prob = self.gate(flat).softmax(-1)
        w, idx = prob.topk(self.k, -1)
        w = w / w.sum(-1, keepdim=True)
        out = torch.zeros_like(flat)
        for e, expert in enumerate(self.experts):
            tok, slot = (idx == e).nonzero(as_tuple=True)
            if tok.numel():
                out.index_add_(0, tok, expert(flat[tok]) * w[tok, slot, None])
        E = len(self.experts)
        load = F.one_hot(idx, E).sum((0, 1)).float() / idx.numel()
        self.load = load.detach()
        # Switch-style loss: E * <fraction routed, mean gate probability>; equals 1 when uniform.
        self.aux = E * (load * prob.mean(0)).sum()
        return out.view_as(x)


class Block(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.n1, self.n2 = nn.RMSNorm(c.dim), nn.RMSNorm(c.dim)
        self.att = Attention(c)
        self.ff = MoE(c) if c.experts else SwiGLU(c.dim, c.hidden)
        self.drop = nn.Dropout(c.dropout)

    def forward(self, x, rope, cache=None):
        x = x + self.drop(self.att(self.n1(x), rope, cache))
        return x + self.drop(self.ff(self.n2(x)))


class LM(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        self.emb = nn.Embedding(c.vocab, c.dim)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.layers))
        self.norm = nn.RMSNorm(c.dim)
        self.head = nn.Linear(c.dim, c.vocab, bias=False)
        self.head.weight = self.emb.weight
        self.register_buffer("rope", rope_table(c.dim // c.heads, c.ctx), persistent=False)
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.normal_(p, std=0.02)

    def forward(self, idx, target=None, caches=None, pos=0):
        x = self.emb(idx)
        rope = self.rope[pos:pos + idx.size(1)]
        for i, b in enumerate(self.blocks):
            x = b(x, rope, None if caches is None else caches[i])
        logits = self.head(self.norm(x))
        if target is None:
            return logits, None
        return logits, F.cross_entropy(logits.flatten(0, 1), target.flatten())

    def moe_layers(self):
        return [b.ff for b in self.blocks if isinstance(b.ff, MoE)]

    def aux_loss(self):
        layers = self.moe_layers()
        return self.c.balance * sum(m.aux for m in layers) / len(layers) if layers else 0.0

    @torch.no_grad()
    def generate(self, idx, n, temperature=0.8, use_cache=True):
        """Sample n tokens. temperature=0 is greedy. Total length must fit in ctx."""
        assert idx.size(1) + n <= self.c.ctx
        self.eval()
        caches = [{} for _ in self.blocks] if use_cache else None
        logits, _ = self(idx, caches=caches)
        for i in range(n):
            last = logits[:, -1]
            nxt = last.argmax(-1, keepdim=True) if temperature == 0 else \
                torch.multinomial((last / temperature).softmax(-1), 1)
            idx = torch.cat([idx, nxt], 1)
            if i == n - 1:
                break
            if use_cache:
                logits, _ = self(nxt, caches=caches, pos=idx.size(1) - 1)
            else:
                logits, _ = self(idx)
        return idx
