import math

import pytest
import torch

from redmall.data import Catalog, collate, histories
from redmall.engine import load, save, train
from redmall.model import objective
from redmall.retrieval import metrics, recommend


def test_window_uses_last_five_and_stable_tie(catalog):
    rows = [
        {"history": list("abc"), "targets": ["k", "f"], "unclicked": [list("iiieeab"), []]},
        {"history": [], "targets": ["a"]},
    ]
    b = collate(rows, catalog, 2)
    assert b.history.tolist() == [[[0, 0, 1], [0, 1, 0]], [[-1] * 3, [-1] * 3]]
    assert b.owner.tolist() == [0, 0, 1]
    assert b.negative.tolist() == [0, -1, -1]
    assert collate(rows, catalog, 2, use_exposure=False).negative.tolist() == [-1] * 3


@pytest.mark.parametrize(
    "bad",
    [
        {"history": ["absent"], "targets": ["a"]},
        {"history": [], "targets": []},
        {"history": [], "targets": ["b"], "unclicked": []},
        {"history": "a", "targets": ["a"]},
    ],
)
def test_invalid_sessions(catalog, bad):
    with pytest.raises(ValueError):
        collate([bad], catalog, 2)


def test_invalid_catalog(catalog):
    for row in [
        {"item": "foo", "sid": [-1, 2, 3]},
        {"item": "bar", "sid": [1, 2]},
        {"item": "baz", "sid": [0, 0, 0], "gpm": -1},
        catalog.rows[0],
    ]:
        with pytest.raises(ValueError):
            Catalog([catalog.rows[0], row])


def test_causality_and_independent_targets(model, catalog):
    model.eval()
    row = {"history": ["d", "a"], "targets": ["a", "k", "c"]}
    batched = model(collate([row], catalog, 5))[0]
    for i, item in enumerate(row["targets"]):
        single = model(collate([dict(row, targets=[item])], catalog, 5))[0]
        for x, y in zip(batched, single, strict=True):
            torch.testing.assert_close(x[i], y[0], atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(batched[0][0], batched[0][1])
    torch.testing.assert_close(batched[1][0], batched[1][2])
    assert not torch.allclose(batched[2][0], batched[2][2])


@pytest.mark.parametrize("seq", [[], ["a"]])
def test_padding_and_empty_history(model, catalog, seq):
    row = {"history": seq, "targets": ["d"]}
    longer = {"history": list("ade"), "targets": ["a"]}
    a = model(collate([row], catalog, 5))[0]
    b = model(collate([row, longer], catalog, 5))[0]
    for x, y in zip(a, b, strict=True):
        assert torch.isfinite(x).all()
        torch.testing.assert_close(x[0], y[0], atol=1e-6, rtol=1e-5)


def test_exposure_objective(model, catalog):
    b = collate(
        [{"history": ["a"], "targets": ["b", "j"], "unclicked": [["g"], []]}], catalog, 5
    )
    z = model(b)[0]
    nll = sum(
        -x.log_softmax(-1)[torch.arange(2), b.positive[:, i]].sum() for i, x in enumerate(z)
    )
    neg = -torch.log1p(-z[0][0].softmax(-1)[1])
    loss = objective(model, b, alpha=0.4, router_weight=0)
    torch.testing.assert_close(loss, (nll + 0.4 * neg) / 3)
    loss.backward()
    for p in [
        model.embeds[0].weight,
        model.fusion.mix[1].weight,
        model.decoder[0].moe.router.weight,
    ]:
        assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0


def test_extreme_suppression_no_nan(model, catalog):
    with torch.no_grad():
        model.heads[0].bias[1] = 1000.0
    batch = collate([{"history": [], "targets": ["c"], "unclicked": [["f"]]}], catalog, 3)
    loss = objective(model, batch)
    loss.backward()
    assert torch.isfinite(loss) and loss > 900
    assert torch.isfinite(model.heads[0].bias.grad).all()


def test_exact_beam_matches_teacher_forcing(model, catalog):
    model.eval()
    keys = list(catalog.codes)
    b = collate([{"history": ["d"], "targets": keys}], catalog, 4)
    scores = sum(
        x.log_softmax(-1)[torch.arange(len(keys)), b.positive[:, i]]
        for i, x in enumerate(model(b)[0])
    )
    results = recommend(model, catalog, ["d"], beam=20, k=20)
    assert set(x["item"] for x in results) == set(keys)
    assert [x["logp"] for x in results] == pytest.approx(
        sorted(scores.tolist(), reverse=True), abs=1e-5
    )
    for x in results:
        assert x["logp"] == pytest.approx(scores[keys.index(x["item"])].item(), abs=1e-5)


def test_beam_masks_and_collisions(model, catalog):
    assert catalog.buckets[(1, 0, 0)] == ["m", "e"]
    seen = [k for k in catalog.codes if k not in ("e", "m")]
    assert [
        r["item"] for r in recommend(model, catalog, seen, beam=1, per_sid=1, exclude_seen=True)
    ] == ["m"]
    assert recommend(model, catalog, seen + ["m"], beam=1, exclude_seen=True)[0]["item"] == "e"
    assert recommend(model, catalog, list(catalog.codes), exclude_seen=True) == []
    sparse = Catalog([{"item": "x", "sid": [2, 1, 1]}])
    assert recommend(model, sparse, [])[0]["sid"] == [2, 1, 1]


def test_metrics():
    recall, ndcg = metrics(["c", "b", "a"], ["b", "a", "b"], 2)
    assert recall == 0.5
    assert ndcg == pytest.approx((1 / math.log2(3)) / (1 + 1 / math.log2(3)))


def test_checkpoint_and_update(model, catalog, tmp_path):
    before = model.start.detach().clone()
    rows = [{"history": ["a"], "targets": ["j"]}]
    loss = train(model, catalog, rows, epochs=1)
    assert math.isfinite(loss[0]) and not torch.equal(before, model.start)
    save(tmp_path / "model.pt", model, catalog)
    restored, restored_catalog = load(tmp_path / "model.pt")
    assert restored.cfg == model.cfg
    assert recommend(restored, restored_catalog, []) == recommend(model, catalog, [])
    assert histories([{"history": []}], catalog, 1).shape == (1, 0, 3)
