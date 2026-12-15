"""Sequence-aware two-stream projections and an EMA residual quantizer."""

import torch
from torch import nn
from torch.nn import functional as F

from .data import valid_number


def features(rows):
    ids = [row.get("item") for row in rows]
    if any(not isinstance(k, str) or not k for k in ids) or len(set(ids)) != len(ids):
        raise ValueError("expected unique nonempty item strings")
    streams = []
    for field in ("text", "visual"):
        values = [row.get(field) for row in rows]
        if not all(isinstance(v, list) and v and all(map(valid_number, v)) for v in values):
            raise ValueError(f"invalid {field} feature vector")
        if len(set(map(len, values))) != 1:
            raise ValueError(f"inconsistent {field} width")
        streams.append(torch.tensor(values, dtype=torch.float32))
    return tuple(streams)


class Fusion(nn.Module):
    def __init__(self, text_dim, visual_dim, width):
        super().__init__()
        self.text = nn.Linear(text_dim, width)
        self.visual = nn.Linear(visual_dim, width)
        self.gate = nn.Linear(2 * width, width)

    def forward(self, text, visual):
        t, v = self.text(text), self.visual(visual)
        g = self.gate(torch.cat([t, v], -1)).sigmoid()
        return g * t + (1 - g) * v


class Codebook(nn.Module):
    def __init__(self, size, width, decay=0.995):
        super().__init__()
        self.decay = decay
        self.register_buffer("centers", torch.zeros(size, width))
        self.register_buffer("mass", torch.ones(size))
        self.register_buffer("total", torch.zeros(size, width))
        self.register_buffer("ready", torch.tensor(False))

    @torch.no_grad()
    def assign(self, residual):
        k = len(self.mass)
        if not self.ready:
            if not self.training:
                raise ValueError("fit codebooks before inference")
            indices = torch.randperm(len(residual), device=residual.device)
            self.centers.copy_(
                residual[indices[torch.arange(k, device=residual.device) % len(indices)]]
            )
            self.total.copy_(self.centers)
            self.ready.fill_(True)
        ids = torch.cdist(residual, self.centers).argmin(1)
        chosen = self.centers[ids]
        if self.training:
            freq = torch.bincount(ids, minlength=k).to(self.mass)
            sums = torch.zeros_like(self.total).index_add_(0, ids, residual)
            self.mass.lerp_(freq, 1 - self.decay)
            self.total.lerp_(sums, 1 - self.decay)
            # Relative to uniform use. Reset both sufficient statistics.
            dead = self.mass < 0.2 * self.mass.mean()
            if dead.any():
                fresh = torch.randint(len(residual), (int(dead.sum()),), device=residual.device)
                self.mass[dead] = self.mass.mean()
                self.total[dead] = residual[fresh] * self.mass[dead, None]
            self.centers.copy_(self.total / self.mass[:, None])
        return ids, chosen


class Tokenizer(nn.Module):
    def __init__(self, text_dim, visual_dim, width=32, sizes=(8, 4, 2)):
        super().__init__()
        if len(sizes) != 3 or min(sizes) < 2:
            raise ValueError("three codebook sizes >= 2 required")
        self.fusion = Fusion(text_dim, visual_dim, width)
        self.transition = nn.Linear(width, width)
        self.encoder = nn.Sequential(
            nn.Linear(width, width), nn.GELU(), nn.Linear(width, width)
        )
        self.books = nn.ModuleList(Codebook(k, width) for k in sizes)
        self.decoder = nn.Sequential(
            nn.Linear(width, width), nn.GELU(), nn.Linear(width, width)
        )

    def forward(self, x, commitment=0.25):
        z = self.encoder(x)
        residual = z
        ids, penalties = [], []
        for book in self.books:
            code, center = book.assign(residual.detach())
            ids.append(code)
            residual = residual - center
            penalties.append(residual.square().sum(-1).mean())
        quantized = z - residual.detach()  # Identity derivative wrt z.
        recon = self.decoder(quantized)
        loss = (recon - x).square().sum(-1).mean() + commitment * sum(penalties)
        return torch.stack(ids, dim=1), loss


def fit_tokenizer(rows, sessions, sizes, epochs=5, batch_size=128, lr=1e-3):
    """Fit content projections on adjacent training events, then freeze for RQ."""
    text, visual = features(rows)
    cfg = dict(text_dim=text.size(1), visual_dim=visual.size(1), sizes=tuple(sizes))
    model = Tokenizer(**cfg)
    index = {row["item"]: i for i, row in enumerate(rows)}
    pairs = []
    for row in sessions:
        seq = [index[k] for k in row["history"] + row["targets"]]
        pairs.extend(zip(seq[:-1], seq[1:], strict=True))
    if not pairs:
        raise ValueError("need at least one training transition")
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    pairs = torch.tensor(pairs)

    def update(loss):
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()

    for _ in range(epochs):
        for idx in torch.randperm(len(pairs)).split(batch_size):
            x = model.fusion(text, visual)
            src, dst = pairs[idx].unbind(1)
            logits = model.transition(x[src]) @ x.T
            update(F.cross_entropy(logits, dst))
    x = model.fusion(text, visual).detach()
    for _ in range(epochs):
        for idx in torch.randperm(len(x)).split(batch_size):
            _, loss = model(x[idx])
            update(loss)
    model.eval()
    return model, cfg


@torch.no_grad()
def make_catalog(model, rows):
    model.eval()
    codes, _ = model(model.fusion(*features(rows)))
    return [
        {**{k: row[k] for k in ("item", "gpm", "opm") if k in row}, "sid": code}
        for row, code in zip(rows, codes.tolist(), strict=True)
    ]
