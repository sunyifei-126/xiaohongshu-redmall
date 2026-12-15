"""Catalog snapshots, chronological sessions and target-to-history indices."""

import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

SID = tuple[int, int, int]


def read_rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if not rows or not all(isinstance(r, dict) for r in rows):
        raise ValueError("expected nonempty JSON Lines of objects")
    return rows


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=stream)


def valid_number(x):
    return type(x) in (int, float) and math.isfinite(x)


class Catalog:
    def __init__(self, rows):
        self.rows = rows
        self.codes: dict[str, SID] = {}
        self.buckets: dict[SID, list[str]] = {}
        self.children: dict[tuple, set[int]] = {}
        posterior = {}
        for row in rows:
            item, code = row.get("item"), row.get("sid")
            if not isinstance(item, str) or not item or item in self.codes:
                raise ValueError("expected a unique, nonempty item string")
            if (
                not isinstance(code, list)
                or len(code) != 3
                or any(type(v) is not int or v < 0 for v in code)
            ):
                raise ValueError(f"invalid three-level SID for {item}")
            gpm, opm = row.get("gpm", 0), row.get("opm", 0)
            if any(not valid_number(x) or x < 0 for x in (gpm, opm)):
                raise ValueError("gpm and opm must be finite and nonnegative")
            posterior[item] = 0.8 * math.log1p(gpm) + 0.2 * math.log1p(opm)
            sid = tuple(code)
            self.codes[item] = sid
            self.buckets.setdefault(sid, []).append(item)
            for level, value in enumerate(sid):
                self.children.setdefault(sid[:level], set()).add(value)
        if not self.codes:
            raise ValueError("empty catalog")
        for items in self.buckets.values():
            items.sort(key=lambda item: (-posterior[item], item))
        self.sizes = tuple(
            max(2, max(col) + 1) for col in zip(*self.codes.values(), strict=True)
        )

    def lookup(self, items):
        if not isinstance(items, list) or any(
            not isinstance(key, str) or key not in self.codes for key in items
        ):
            raise ValueError("expected an array of known item strings")
        return [self.codes[key] for key in items]


@dataclass
class Batch:
    history: Tensor  # [B, T, 3], right-padded with -1
    owner: Tensor  # [P] maps each target to one of B histories
    positive: Tensor  # [P, 3]
    negative: Tensor  # [P], first-level token or -1


def histories(rows, catalog, limit):
    if not rows or limit < 1:
        raise ValueError("need requests and positive history limit")
    sequences = [catalog.lookup(row.get("history"))[-limit:] for row in rows]
    data = torch.full((len(rows), max(map(len, sequences)), 3), -1, dtype=torch.long)
    for i, seq in enumerate(sequences):
        if seq:
            data[i, : len(seq)] = torch.tensor(seq)
    return data


def collate(rows, catalog, limit, *, use_exposure=True):
    history = histories(rows, catalog, limit)
    owner, positive, negative = [], [], []
    for i, row in enumerate(rows):
        targets = catalog.lookup(row.get("targets"))
        if not targets:
            raise ValueError("need at least one target per training row")
        windows = row.get("unclicked", [[] for _ in targets])
        if not isinstance(windows, list) or len(windows) != len(targets):
            raise ValueError("unclicked must supply one window per target")
        for sid, window in zip(targets, windows, strict=True):
            negatives = catalog.lookup(window)[-5:]
            if use_exposure and negatives:
                counts = Counter(x[0] for x in negatives)
                prefix = min(counts, key=lambda k: (-counts[k], k))
            else:
                prefix = -1
            owner.append(i)
            positive.append(sid)
            negative.append(prefix)
    return Batch(history, torch.tensor(owner), torch.tensor(positive), torch.tensor(negative))
