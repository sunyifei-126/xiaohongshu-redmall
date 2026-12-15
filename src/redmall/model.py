"""Three-level semantic IDs, bidirectional history and causal SID generation."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .data import Batch


@dataclass(frozen=True)
class Config:
    sizes: tuple[int, int, int]
    width: int = 32
    heads: int = 4
    blocks: int = 2
    experts: int = 4
    history_limit: int = 20
    sid_fusion: bool = True
    gates: bool = True
    dropout: float = 0.0

    def __post_init__(self):
        if len(self.sizes) != 3 or min(self.sizes) < 2:
            raise ValueError("expected three vocabulary sizes >= 2")
        if min(self.width, self.heads, self.blocks, self.experts, self.history_limit) < 1:
            raise ValueError("dimensions must be positive")
        if self.width % self.heads:
            raise ValueError("width must be divisible by heads")


class SIDEncoder(nn.Module):
    """Eqs. 11–13. Mix levels independently for each feature channel."""

    def __init__(self, width):
        super().__init__()
        self.mix = nn.Sequential(
            nn.LayerNorm(3), nn.Linear(3, 12), nn.GELU(), nn.Linear(12, 3), nn.LayerNorm(3)
        )
        self.maps = nn.ModuleList(
            nn.Sequential(nn.Linear(3 * width, width), nn.GELU(), nn.Linear(width, width))
            for _ in range(3)
        )

    def forward(self, x):
        # [B,T,3,D] -> [B,T,D,3] -> [B,T,3D]
        fused = self.mix(x.transpose(-2, -1)).transpose(-2, -1).flatten(-2)
        return x + torch.stack([project(fused) for project in self.maps], dim=-2)


class Expert(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.norm = nn.RMSNorm(width)
        self.branches = nn.Linear(width, 4 * width, bias=False)
        self.out = nn.Linear(2 * width, width, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        a, b = self.branches(self.norm(x)).chunk(2, -1)
        return self.drop(self.out(self.drop(F.silu(a) * b)))


class SparseMoE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.router = nn.Linear(cfg.width, cfg.experts, bias=False)
        self.experts = nn.ModuleList(Expert(cfg.width, cfg.dropout) for _ in range(cfg.experts))

    def forward(self, x):
        flat = x.flatten(0, 1)
        logits = self.router(flat)
        count = len(self.experts)
        weights, ids = logits.topk(min(count, 2), -1)
        weights = weights.softmax(-1)
        out = torch.zeros_like(flat)
        for index, expert in enumerate(self.experts):
            tokens, slots = (ids == index).nonzero(as_tuple=True)
            if tokens.numel():
                delta = expert(flat[tokens]) * weights[tokens, slots, None]
                out.index_add_(0, tokens, delta)
        # Mean selected fraction times mean soft routing probability.
        freq = F.one_hot(ids, count).float().mean((0, 1))
        balance = (
            count * (freq * logits.softmax(-1).mean(0)).sum() if count > 1 else logits.sum() * 0
        )
        return x + out.view_as(x), balance


class DecoderBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg.width
        self.norms = nn.ModuleList(nn.RMSNorm(d) for _ in range(2))
        self.attn = nn.ModuleList(
            nn.MultiheadAttention(d, cfg.heads, batch_first=True) for _ in range(2)
        )
        self.gates = nn.ModuleList(nn.Linear(d, d) for _ in range(2)) if cfg.gates else None
        self.moe = SparseMoE(cfg)

    def forward(self, x, memory, padding):
        causal = torch.ones(x.size(1), x.size(1), dtype=torch.bool, device=x.device).triu(1)
        for i in range(2):
            q = self.norms[i](x)
            if i == 0:
                out = self.attn[i](q, q, q, attn_mask=causal, need_weights=False)[0]
            else:
                out = self.attn[i](
                    q, memory, memory, key_padding_mask=padding, need_weights=False
                )[0]
            if self.gates is not None:
                out = out * self.gates[i](q).sigmoid()
            x = x + out
        return self.moe(x)


class EncoderBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg.width
        self.norm = nn.RMSNorm(d)
        self.attn = nn.MultiheadAttention(d, cfg.heads, batch_first=True)
        self.ffn = nn.Sequential(
            nn.RMSNorm(d), nn.Linear(d, d * 4), nn.GELU(), nn.Linear(d * 4, d)
        )

    def forward(self, x, padding):
        z = self.norm(x)
        x = x + self.attn(z, z, z, key_padding_mask=padding, need_weights=False)[0]
        return x + self.ffn(x)


class RedMall(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        d = cfg.width
        self.embeds = nn.ModuleList(nn.Embedding(k, d) for k in cfg.sizes)
        self.fusion = SIDEncoder(d) if cfg.sid_fusion else nn.Identity()
        self.context = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.position = nn.Embedding(1 + 3 * cfg.history_limit, d)
        self.encoder = nn.ModuleList(EncoderBlock(cfg) for _ in range(cfg.blocks))
        self.start = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.decoder = nn.ModuleList(DecoderBlock(cfg) for _ in range(cfg.blocks))
        self.norm = nn.RMSNorm(d)
        self.heads = nn.ModuleList(nn.Linear(d, k) for k in cfg.sizes)

    def encode(self, history):
        if (
            history.ndim != 3
            or history.size(-1) != 3
            or history.size(1) > self.cfg.history_limit
        ):
            raise ValueError("expected history [batch, time <= history_limit, 3]")
        mask = (history == -1).flatten(1)
        padding = F.pad(mask, (1, 0), value=False)
        safe = history.masked_fill(history == -1, 0)
        x = torch.stack([e(safe[:, :, i]) for i, e in enumerate(self.embeds)], dim=2)
        x = self.fusion(x).flatten(1, 2)
        x = torch.cat([self.context.expand(history.size(0), -1, -1), x], dim=1)
        x = x + self.position(torch.arange(x.size(1), device=x.device))
        for block in self.encoder:
            x = block(x, padding)
        return x, padding

    def decode(self, memory, padding, prefix):
        """prefix [P,0..2]. Head i sees BOS and only the first i codes."""
        if prefix.ndim != 2 or prefix.size(1) > 2:
            raise ValueError("prefix must have zero to two levels")
        tokens = [self.start.expand(prefix.size(0), -1, -1)]
        tokens.extend(self.embeds[i](prefix[:, i : i + 1]) for i in range(prefix.size(1)))
        x = torch.cat(tokens, 1)
        loads = []
        for layer in self.decoder:
            x, aux = layer(x, memory, padding)
            loads.append(aux)
        x = self.norm(x)
        logits = [self.heads[i](x[:, i]) for i in range(x.size(1))]
        return logits, torch.stack(loads).mean()

    def forward(self, batch: Batch):
        memory, padding = self.encode(batch.history)
        return self.decode(memory[batch.owner], padding[batch.owner], batch.positive[:, :2])


def objective(model, batch, alpha=1.0, router_weight=0.01):
    """Eqs. 20–23. Count only the observed negative prefixes."""
    logits, balance = model(batch)
    pos = sum(
        F.cross_entropy(z, batch.positive[:, i], reduction="sum") for i, z in enumerate(logits)
    )
    valid = batch.negative.ge(0)
    z = logits[0][valid]
    # -log(1-p_k) via two log partitions, stable even if p_k rounds to 1.
    excluded = z.scatter(1, batch.negative[valid, None], -torch.inf)
    neg = (z.logsumexp(-1) - excluded.logsumexp(-1)).sum()
    total = (pos + alpha * neg) / (len(batch.owner) + len(z))
    return total + router_weight * balance
