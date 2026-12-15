# RedMall · Generative recommendation in PyTorch

[简体中文](README.zh-CN.md) · [Method and equations](docs/method.md) · [Data guide](docs/data.md) · [Checks](docs/validation.md)

RedMall retrieves items by generating a three-level semantic ID (SID) from a sequence of interactions. This PyTorch project trains on several targets per history, uses unclicked exposures to suppress unwanted prefixes, and resolves generated codes to real catalog entries. The method follows [RedMall: Generative Recommendation for Large-Scale E-commerce](https://arxiv.org/abs/2611.08519).

## What's included

| Stage | Implementation |
| --- | --- |
| Build a catalog | [Gated feature fusion and residual quantization](src/redmall/tokenizer.py), or a ready-to-use synthetic catalog |
| Encode history | [SID level mixing and bidirectional attention](src/redmall/model.py) with padding and empty-history support |
| Generate codes | A causal decoder with gated self-attention, gated cross-attention, and top-2 expert routing |
| Train and align | [Multi-target training](src/redmall/engine.py), exposure suppression and optional [offline GRPO with LambdaRank](src/redmall/alignment.py) |
| Retrieve and measure | [Prefix-constrained beam search](src/redmall/retrieval.py), within-SID ordering, Recall and NDCG at 5 and 10 |

## Run a complete example

From a checkout or an unpacked source distribution, use Python 3.11+ in a fresh environment. The example needs only the supplied synthetic rows. Outputs go to `artifacts/`.

```bash
python -m pip install -e '.[dev]'
redmall train --catalog examples/catalog.jsonl --data examples/train.jsonl --checkpoint artifacts/model.pt
redmall predict --checkpoint artifacts/model.pt --data examples/queries.jsonl --k 3 --exclude-seen
redmall evaluate --checkpoint artifacts/model.pt --data examples/test.jsonl
python -m pytest -q
```

The checkpoint carries the item catalog, model settings and weights. To query one history in Python, pass item keys in chronological order.

```python
from redmall.engine import load
from redmall.retrieval import recommend

model, catalog = load("artifacts/model.pt")
print(recommend(model, catalog, ["a", "b", "c"], k=3, exclude_seen=True))
```

On the [tested CPU configuration](docs/validation.md), this query returned the following items. Log probabilities are rounded.

| item | sid | logp | within_sid |
| --- | --- | ---: | ---: |
| f | [1, 0, 1] | -1.386 | 1 |
| m | [1, 0, 0] | -1.405 | 1 |
| e | [1, 0, 0] | -1.405 | 2 |

Items `m` and `e` share a path, so their generation scores match. Historical value and order statistics place `m` first. Try `--per-sid 1` to reserve space for more distinct paths. Each line from `predict` contains a `results` array with the four fields above. A narrow beam or a fully filtered catalog can produce fewer than `k` results.

## Extend the experiment

1. Inspect [catalog and session rows](docs/data.md). Start at `collate` to see how several targets share one history without seeing each other.
2. Trace `RedMall.encode`, `decode` and `objective` in [model.py](src/redmall/model.py). Compare full teacher forcing with the three generation steps in [retrieval.py](src/redmall/retrieval.py).
3. [Fit and reload a tokenizer or prepare MovieLens 1M](docs/data.md). Use only training events to fit the tokenizer.
4. [Compare ablations and run offline alignment](docs/method.md). Use the same catalog and evaluation requests for each comparison.

The defaults use width 32, two blocks per stack and four experts. The project accepts precomputed content features and optional reward predictions. Industrial encoders, SIM distillation, production serving optimizations and the full benchmark runs are outside the verified scope. Synthetic outputs demonstrate the pipeline only.

[Paper and citation](CITATION.cff) · [MIT license](LICENSE)
