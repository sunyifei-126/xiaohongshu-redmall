"""Offline group-relative updates with feedback and swap-weighted ranking."""

import torch
from torch.nn import functional as F

from .data import histories, valid_number


def reward(codes, clicks, predictions=None):
    """Eqs. 24–25. Match individual levels, then take the best single click."""
    scores = torch.zeros(len(codes), device=codes.device)
    if clicks:
        labels = torch.tensor(clicks[:5], device=codes.device)
        scores = (codes[:, None] == labels).sum(-1).amax(1).float()
    if predictions is not None:
        scores = scores + predictions.detach().sum(-1)
    return scores


def lambda_rank(scores, rewards):
    """Eq. 26 over one group. Treat the current ranks as constants."""
    rewards = rewards.detach()
    order = scores.detach().argsort(descending=True, stable=True)
    discount = (
        torch.arange(2, len(scores) + 2, device=scores.device).float().log2().reciprocal()
    )
    by_item = discount[order.argsort()]
    gain = torch.exp2(rewards) - 1
    idcg = (gain.sort(descending=True).values * discount).sum().clamp_min(1e-8)
    preferred = rewards[:, None] > rewards
    delta = (gain[:, None] - gain) * (by_item[:, None] - by_item)
    penalty = F.softplus(scores[None, :] - scores[:, None])
    return (penalty * delta.abs() / idcg)[preferred].sum()


def legal_logits(logits, prefixes, catalog):
    allowed = torch.zeros_like(logits, dtype=torch.bool)
    for i, prefix in enumerate(prefixes.tolist()):
        allowed[i, list(catalog.children[tuple(prefix)])] = True
    return logits.masked_fill(~allowed, -torch.inf)


@torch.no_grad()
def sample_group(model, catalog, history, size):
    memory, mask = model.encode(history)
    prefix = torch.empty(size, 0, dtype=torch.long, device=history.device)
    old = []
    for _ in range(3):
        logits, _ = model.decode(memory.expand(size, -1, -1), mask.expand(size, -1), prefix)
        logp = legal_logits(logits[-1], prefix, catalog).log_softmax(-1)
        token = torch.multinomial(logp.exp(), 1)
        old.append(logp.gather(1, token).squeeze(1))
        prefix = torch.cat([prefix, token], dim=1)
    return prefix, torch.stack(old, 1)


def group_loss(model, catalog, history, codes, old, rewards, rank_weight=0.5):
    memory, mask = model.encode(history)
    n = len(codes)
    logits, _ = model.decode(memory.expand(n, -1, -1), mask.expand(n, -1), codes[:, :2])
    constrained, raw = [], []
    for i, z in enumerate(logits):
        ids = codes[:, i : i + 1]
        legal = legal_logits(z, codes[:, :i], catalog)
        constrained.append(legal.log_softmax(-1).gather(1, ids).squeeze(1))
        raw.append(z.log_softmax(-1).gather(1, ids).squeeze(1))
    ratio = (torch.stack(constrained, 1) - old.detach()).exp()
    advantage = (rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-8)
    a = advantage.detach()[:, None]
    policy = -torch.minimum(ratio * a, ratio.clamp(0.8, 1.2) * a).mean()
    return policy + rank_weight * lambda_rank(sum(raw), rewards)


def align(model, catalog, rows, group=32, lr=1e-4, rank_weight=0.5, updates=2):
    """Collect a fresh group per row and reuse its frozen log probabilities."""
    if group < 2 or updates < 1:
        raise ValueError("group must be >= 2 and updates >= 1")
    model.eval()  # Disable dropout for both sampling and differentiable scoring.
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    device = model.start.device
    for row in rows:
        history = histories([row], catalog, model.cfg.history_limit).to(device)
        clicks = catalog.lookup(row.get("targets"))
        lookup = {}
        for entry in row.get("predictions", []):
            sid = catalog.lookup([entry["item"]])[0]
            probs = [entry["pctr"], entry["pcvr"]]
            if sid in lookup or any(not valid_number(x) or not 0 <= x <= 1 for x in probs):
                raise ValueError("expected unique SID predictions in [0,1]")
            lookup[sid] = probs
        codes, old = sample_group(model, catalog, history, group)
        probs = torch.tensor(
            [lookup.get(tuple(code), [0.0, 0.0]) for code in codes.tolist()], device=device
        )
        rewards = reward(codes, clicks, probs)
        for _ in range(updates):
            loss = group_loss(model, catalog, history, codes, old, rewards, rank_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
    return sum(losses) / len(losses)
