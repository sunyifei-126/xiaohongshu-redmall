"""Train, align and query RedMall from JSON Lines."""

import argparse
import json
from pathlib import Path

import torch

from .alignment import align
from .data import Catalog, read_rows, write_rows
from .engine import load, save, train
from .model import Config, RedMall
from .retrieval import evaluate, recommend
from .tokenizer import Tokenizer, fit_tokenizer, make_catalog


def positive(s):
    n = int(s)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    root.add_argument("--seed", type=int, default=17)
    commands = root.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("tokenize", help="Fit a tokenizer and export the SID catalog")
    fit.add_argument("--sizes", nargs=3, type=positive, default=[8, 4, 2])
    transform = commands.add_parser("transform", help="Apply a frozen tokenizer to features")
    for p in (fit, transform):
        p.add_argument("--features", required=True)
        p.add_argument("--tokenizer", required=True, type=Path)
        p.add_argument("--catalog", required=True)

    sup = commands.add_parser("train", help="Train on sessions with one or more targets")
    sup.add_argument("--catalog", required=True)
    sup.add_argument("--width", type=positive, default=32)
    sup.add_argument("--heads", type=positive, default=4)
    sup.add_argument("--blocks", type=positive, default=2)
    sup.add_argument("--experts", type=positive, default=4, help="Use 1 for dense FFN")
    sup.add_argument("--history-limit", type=positive, default=20)
    sup.add_argument("--no-fusion", action="store_true")
    sup.add_argument("--no-gates", action="store_true")
    sup.add_argument("--exposure", type=float, default=1.0, help="Use 0 to omit negatives")
    for p in (fit, sup):
        p.add_argument("--epochs", type=positive, default=5)
        p.add_argument("--batch-size", type=positive, default=128 if p is fit else 16)
        p.add_argument("--lr", type=float, default=1e-3)

    rl = commands.add_parser("align", help="Run offline GRPO with LambdaRank")
    rl.add_argument("--group", type=positive, default=32)
    rl.add_argument("--updates", type=positive, default=2)
    rl.add_argument("--lr", type=float, default=1e-4)
    rl.add_argument("--rank-weight", type=float, default=0.5)
    rl.add_argument("--output", required=True)
    pred = commands.add_parser("predict", help="Return a ranked list for each history")
    pred.add_argument("--k", type=positive, default=10)
    pred.add_argument("--per-sid", type=positive, default=40)
    pred.add_argument("--exclude-seen", action="store_true")
    ev = commands.add_parser("evaluate", help="Measure item recall and NDCG")
    for p in (pred, ev):
        p.add_argument("--beam", type=positive, default=10)
    for p in (fit, sup, rl, pred, ev):
        p.add_argument("--data", required=True, help="JSON Lines sessions")
    for p in (sup, rl, pred, ev):
        p.add_argument("--checkpoint", required=True)
    return root


def emit(result):
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


def main(argv=None):
    args = parser().parse_args(argv)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    cmd = args.command
    if cmd in {"tokenize", "transform"}:
        items = read_rows(args.features)
        if cmd == "tokenize":
            model, cfg = fit_tokenizer(
                items, read_rows(args.data), args.sizes, args.epochs, args.batch_size, args.lr
            )
            args.tokenizer.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"config": cfg, "weights": model.state_dict()}, args.tokenizer)
        else:
            state = torch.load(args.tokenizer, map_location="cpu", weights_only=True)
            model = Tokenizer(**state["config"])
            model.load_state_dict(state["weights"])
        catalog = Catalog(make_catalog(model, items))
        write_rows(args.catalog, catalog.rows)
        emit({"items": len(items), "distinct_sids": len(catalog.buckets)})
        return

    rows = read_rows(args.data)
    if cmd == "train":
        catalog = Catalog(read_rows(args.catalog))
        cfg = Config(
            catalog.sizes,
            args.width,
            args.heads,
            args.blocks,
            args.experts,
            args.history_limit,
            not args.no_fusion,
            not args.no_gates,
        )
        model = RedMall(cfg)
        losses = train(
            model, catalog, rows, args.epochs, args.batch_size, args.lr, args.exposure
        )
        save(args.checkpoint, model, catalog)
        emit({"epoch_losses": losses})
        return
    model, catalog = load(args.checkpoint)
    if cmd == "predict":
        for row in rows:
            emit(
                {
                    "results": recommend(
                        model,
                        catalog,
                        row.get("history"),
                        args.k,
                        args.beam,
                        args.per_sid,
                        args.exclude_seen,
                    )
                }
            )
    elif cmd == "evaluate":
        emit(evaluate(model, catalog, rows, args.beam))
    elif cmd == "align":
        loss = align(model, catalog, rows, args.group, args.lr, args.rank_weight, args.updates)
        save(args.output, model, catalog)
        emit({"mean_alignment_loss": loss})
