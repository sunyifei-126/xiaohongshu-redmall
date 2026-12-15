from pathlib import Path
from runpy import run_path

import pytest
import torch

from redmall.data import read_rows
from redmall.tokenizer import Codebook, Tokenizer, features, fit_tokenizer, make_catalog

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_ema_and_dead_code():
    book = Codebook(2, 1, decay=0.5)
    book.ready.fill_(True)
    book.centers.copy_(torch.tensor([[0.0], [10.0]]))
    book.total.copy_(book.centers)
    ids, q = book.assign(torch.tensor([[1.0], [8.0]]))
    assert ids.tolist() == [0, 1]
    assert q.tolist() == [[0.0], [10.0]]
    assert book.centers.tolist() == [[0.5], [9.0]]
    book.assign(torch.ones(50, 1))
    assert book.centers[1].item() == pytest.approx(1)


def test_straight_through_and_frozen_inference():
    tokenizer = Tokenizer(2, 3, width=8, sizes=(4, 3, 2))
    x = torch.randn(10, 8)
    codes, loss = tokenizer(x, commitment=0)
    assert codes.shape == (10, 3)
    loss.backward()
    assert tokenizer.encoder[0].weight.grad.abs().sum() > 0
    tokenizer.eval()
    before = {k: v.clone() for k, v in tokenizer.state_dict().items()}
    tokenizer(x + 1)
    assert all(torch.equal(v, before[k]) for k, v in tokenizer.state_dict().items())


def test_feature_validation():
    with pytest.raises(ValueError):
        features([{"item": "a", "text": [1.0], "visual": [float("nan")]}])


def test_movielens_5core_leave_one_out_and_fit(tmp_path):
    convert = run_path(str(EXAMPLES / "movielens.py"))["convert"]
    # Reverse the file. Break time ties by original record order.
    movies = [f"{i}::Movie {i}::A|B" for i in range(1, 23)]
    events = [f"{u}::{i}::4::{i}" for u in range(1, 6) for i in range(1, 22)]
    events += ["6::22::5::1"]
    (tmp_path / "movies.dat").write_text("\n".join(movies))
    (tmp_path / "ratings.dat").write_text("\n".join(reversed(events)))
    out = tmp_path / "splits"
    convert(tmp_path, out)
    rows = read_rows(out / "train.jsonl")
    assert len(rows) == 5 and rows[0]["history"] == [str(i) for i in range(2, 15)]
    assert rows[0]["targets"] == ["15", "16", "17", "18", "19"]
    assert read_rows(out / "valid.jsonl")[0]["targets"] == ["20"]
    assert read_rows(out / "test.jsonl")[0]["history"][-1] == "20"
    assert read_rows(out / "test.jsonl")[0]["targets"] == ["21"]
    items = read_rows(out / "features.jsonl")
    model, cfg = fit_tokenizer(items, rows, (4, 3, 2), epochs=1)
    restored = Tokenizer(**cfg)
    restored.load_state_dict(model.state_dict())
    assert make_catalog(model, items) == make_catalog(restored, items)
