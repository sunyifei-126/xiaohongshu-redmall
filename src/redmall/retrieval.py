"""Valid-prefix decoding and item-level retrieval metrics."""

import math

import torch

from .data import histories


@torch.no_grad()
def recommend(model, catalog, history, k=10, beam=10, per_sid=40, exclude_seen=False):
    """Keep raw log probabilities on legal paths. Break ties lexicographically."""
    if min(beam, k, per_sid) < 1:
        raise ValueError("beam, k and per_sid must be positive")
    model.eval()
    data = histories([{"history": history}], catalog, model.cfg.history_limit)
    memory, padding = model.encode(data.to(model.start.device))
    banned = set(history) if exclude_seen else set()
    # Prune fully seen buckets before beam truncation.
    blocked = set()
    if banned:
        for sid in {catalog.codes[key] for key in banned}:
            if all(item in banned for item in catalog.buckets[sid]):
                blocked.add(sid)
        for depth in (2, 1):
            for parent in {path[:depth] for path in blocked if len(path) == depth + 1}:
                if all((*parent, c) in blocked for c in catalog.children[parent]):
                    blocked.add(parent)

    paths = [((), 0.0)]
    for _ in range(3):
        n = len(paths)
        tokens = torch.tensor([p for p, _ in paths], dtype=torch.long, device=memory.device)
        outputs, _ = model.decode(memory.expand(n, -1, -1), padding.expand(n, -1), tokens)
        scores = outputs[-1].log_softmax(-1).tolist()
        expansions = [
            ((*prefix, token), score + scores[i][token])
            for i, (prefix, score) in enumerate(paths)
            for token in catalog.children[prefix]
            if (*prefix, token) not in blocked
        ]
        paths = sorted(expansions, key=lambda x: (-x[1], x[0]))[:beam]
        if not paths:
            return []

    result = []
    for sid, score in paths:
        items = (key for key in catalog.buckets[sid] if key not in banned)
        for rank, key in enumerate(items, 1):
            if rank > per_sid:
                break
            result.append({"item": key, "sid": list(sid), "logp": score, "within_sid": rank})
            if len(result) == k:
                return result
    return result


def metrics(ranked, targets, k):
    relevant = set(targets)
    if not relevant or k <= 0:
        raise ValueError("expected targets and a positive cutoff")
    discounts = [1 / math.log2(j + 2) for j in range(k)]
    hits = [j for j, item in enumerate(ranked[:k]) if item in relevant]
    ideal = sum(discounts[: len(relevant)])
    return len(hits) / len(relevant), sum(discounts[j] for j in hits) / ideal


def evaluate(model, catalog, rows, beam=10):
    totals = {f"{metric}@{k}": 0.0 for metric in ("recall", "ndcg") for k in (5, 10)}
    for row in rows:
        catalog.lookup(row.get("targets"))
        result = recommend(model, catalog, row.get("history"), beam=beam)
        for k in (5, 10):
            recall, ndcg = metrics([x["item"] for x in result], row["targets"], k)
            totals[f"recall@{k}"] += recall
            totals[f"ndcg@{k}"] += ndcg
    return {name: value / len(rows) for name, value in totals.items()}
