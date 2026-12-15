"""Supervised training and portable prediction checkpoints."""

from dataclasses import asdict
from pathlib import Path

import torch

from .data import Catalog, collate
from .model import Config, RedMall, objective


def train(model, catalog, rows, epochs=5, batch_size=16, lr=1e-3, exposure=1.0):
    if epochs <= 0 or batch_size <= 0 or lr <= 0 or exposure < 0 or not rows:
        raise ValueError("expected data, positive training settings and nonnegative exposure")
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    losses = []
    model.train()
    for _ in range(epochs):
        epoch = []
        for indices in torch.randperm(len(rows)).split(batch_size):
            batch = collate(
                [rows[j] for j in indices.tolist()],
                catalog,
                model.cfg.history_limit,
                use_exposure=exposure > 0,
            )
            loss = objective(model, batch, alpha=exposure)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            epoch.append(loss.item())
        losses.append(sum(epoch) / len(epoch))
        schedule.step()
    return losses


def save(path, model, catalog):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"config": asdict(model.cfg), "weights": model.state_dict(), "catalog": catalog.rows},
        path,
    )


def load(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = RedMall(Config(**state["config"]))
    catalog = Catalog(state["catalog"])
    if catalog.sizes != model.cfg.sizes:
        raise ValueError("catalog dimensions disagree with checkpoint")
    model.load_state_dict(state["weights"])
    return model.eval(), catalog
