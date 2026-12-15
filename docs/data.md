# Data and checkpoints

Each input file contains one UTF-8 JSON object per line. The [examples](../examples) use invented keys and values. No downloader is required.

## Catalog

```json
{"item":"m","sid":[1,0,0],"gpm":13,"opm":0}
```

An item has one unique, nonempty string key and exactly three nonnegative integer codes. Code 0 is valid. Use compact indices, since each decoder head allocates at least two slots and otherwise uses the largest observed code plus one. Multiple items may share a code path. Optional `gpm` and `opm` are historical gross merchandise value and orders per 1,000 impressions. Both default to zero. Use only values available at prediction time.

## Sessions

```json
{"history":["a","b"],"targets":["c","d"],"unclicked":[["i","j","k"],[]]}
```

- `predict` reads just `history`, ordered oldest to newest. Empty arrays are valid. Unrecognized item keys fail validation. The model keeps the last 20 events by default. Seen-item filtering checks the full supplied history.
- `train` and `evaluate` require a nonempty `targets` array. Use observed interactions after the history cutoff. A target may recur in earlier behavior. Leave validation and test events out of all fitting stages.
- Optional `unclicked` has one array per target. Supply unclicked exposures in chronological order. Each target uses the last five entries of its own window. Equal frequencies select the smaller first-level code. Empty windows contribute no negative. A negative can share its coarse code with a positive. The code retains that signal as specified by the prefix rule.
- `align` uses up to five future clicked items from `targets` for a training request. An empty list gives zero feedback. Optional `"predictions": [{"item":"a","pctr":0.4,"pcvr":0.1}]` supplies at most one pair of probabilities per SID. Missing predictions contribute zero. These scores enter the reward only and are never features of the history encoder.
- `evaluate` macro-averages item-level metrics over requests. Repeated target keys count once. Seen items stay eligible to allow repeat interactions. For a single held-out target, Recall@K is a hit indicator and NDCG@K discounts a hit at rank `r` by `1/log2(1+r)`.

## Learn a catalog

Each feature row contains `item`, two finite numeric arrays `text` and `visual`, and optionally `gpm` and `opm`. Keep each stream's width fixed across items. The project takes vectors as input. To fit on the synthetic transitions and check deterministic export, run the following commands.

```bash
redmall tokenize --features examples/features.jsonl --data examples/train.jsonl --tokenizer artifacts/tokenizer.pt --catalog artifacts/learned.jsonl
redmall transform --features examples/features.jsonl --tokenizer artifacts/tokenizer.pt --catalog artifacts/reloaded.jsonl
redmall train --catalog artifacts/learned.jsonl --data examples/train.jsonl --checkpoint artifacts/learned.pt --epochs 2
redmall evaluate --checkpoint artifacts/learned.pt --data examples/test.jsonl
```

The tokenizer checkpoint includes fusion weights, the residual network and EMA state. `transform` freezes the codebooks. The recommender checkpoint embeds a catalog snapshot, config and weights, so inference uses exactly the training mapping. Retrain the recommender if you change the mapping. Optimizer state is omitted.

## MovieLens 1M

Obtain [MovieLens 1M from GroupLens](https://grouplens.org/datasets/movielens/1m/) and review its [usage license](https://files.grouplens.org/datasets/movielens/ml-1m-README.txt). Keep the data local. The terms address research use, permission for redistribution or commercial use, acknowledgement and endorsement. Cite [Harper and Konstan, 2015](https://doi.org/10.1145/2827872) when reporting results with these data.

Place the extracted `movies.dat` and `ratings.dat` in `data/ml-1m/`. From the project root, run the following commands.

```bash
python examples/movielens.py data/ml-1m data/splits --targets 5
redmall tokenize --features data/splits/features.jsonl --data data/splits/train.jsonl --sizes 128 32 8 --tokenizer artifacts/ml-rq.pt --catalog artifacts/ml.jsonl
redmall train --catalog artifacts/ml.jsonl --data data/splits/train.jsonl --checkpoint artifacts/ml.pt
redmall evaluate --checkpoint artifacts/ml.pt --data data/splits/valid.jsonl
redmall evaluate --checkpoint artifacts/ml.pt --data data/splits/test.jsonl
```

[The converter](../examples/movielens.py) treats each rating as an implicit event. It repeatedly removes users and items with fewer than five events. Each sequence is sorted by timestamp, with source row order breaking ties. From the latest 20 interactions it assigns the last to test, the penultimate to validation and the rest to training. The training tail supplies up to five targets, preserving at least one history event. Test histories include the validation event. Use validation for configuration selection and reserve test for the final report.

This is the per-user leave-one-out protocol in [section 4.1](https://arxiv.org/html/2611.08519v1). Filtering uses full interaction counts before splitting, so this setup does not simulate a global time cutoff. The complete static movie metadata catalog remains eligible. Only training transitions enter the content objective. Hashed title words and genres supply the two streams, with genres as a proxy for missing images. No impression logs are inferred from ratings.
