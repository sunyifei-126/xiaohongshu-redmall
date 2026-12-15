"""Prepare a local MovieLens 1M directory. See docs/data.md for terms and protocol."""

import argparse
import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path

from redmall.data import write_rows


def five_core(events):
    while events:
        users = Counter(e[0] for e in events)
        items = Counter(e[1] for e in events)
        kept = [e for e in events if users[e[0]] >= 5 and items[e[1]] >= 5]
        if len(kept) == len(events):
            return kept
        events = kept
    raise ValueError("empty 5-core")


def vector(tokens, width):
    v = [0] * width
    for word in tokens:
        key = hashlib.sha256(word.lower().encode()).digest()
        v[int.from_bytes(key[:4], "big") % width] += 1
    return v


def convert(source, out, targets=5):
    if not 1 <= targets <= 17:
        raise ValueError("targets must be in [1,17]")
    events = []
    with (source / "ratings.dat").open(encoding="latin-1") as stream:
        for pos, line in enumerate(stream):
            user, item, _, stamp = line.strip().split("::")
            events.append((user, item, int(stamp), pos))
    sequences = defaultdict(list)
    for user, item, ts, pos in five_core(events):
        sequences[user].append((ts, pos, item))
    splits = {"train": [], "valid": [], "test": []}
    for seq in sequences.values():
        ids = [item for _, _, item in sorted(seq)[-20:]]
        train = ids[:-2]
        n = min(targets, len(train) - 1)
        splits["train"].append({"history": train[:-n], "targets": train[-n:]})
        splits["valid"].append({"history": ids[:-2], "targets": ids[-2:-1]})
        splits["test"].append({"history": ids[:-1], "targets": ids[-1:]})

    # The static metadata catalog is available before fitting. Genres proxy
    # the second stream because this collection does not provide image vectors.
    items = []
    with (source / "movies.dat").open(encoding="latin-1") as stream:
        for line in stream:
            item, title, genres = line.strip().split("::")
            items.append(
                {
                    "item": item,
                    "text": vector(re.findall(r"\w+", title), 128),
                    "visual": vector(genres.split("|"), 32),
                }
            )
    known = {row["item"] for row in items}
    if any(e[1] not in known for e in events):
        raise ValueError("missing movie metadata")
    write_rows(out / "features.jsonl", items)
    for name, rows in splits.items():
        write_rows(out / f"{name}.jsonl", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--targets", type=int, default=5)
    args = p.parse_args()
    convert(args.source, args.out, args.targets)
