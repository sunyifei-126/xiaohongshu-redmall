import math

import pytest
import torch

from redmall.alignment import align, group_loss, lambda_rank, reward, sample_group
from redmall.data import histories


def test_feedback_not_prefix_or_cross_click():
    codes = torch.tensor([[1, 2, 0], [3, 0, 4], [1, 9, 2]])
    clicks = [(1, 2, 0), (3, 9, 2)]
    preds = torch.tensor([[0.0, 0.0], [0.1, 0.2], [0.0, 0.0]])
    torch.testing.assert_close(reward(codes, clicks, preds), torch.tensor([3.0, 1.3, 2.0]))
    assert reward(codes, []).sum() == 0
    assert reward(codes, [(5, 5, 5)] * 5 + clicks).sum() == 0


def test_rank_swap():
    s = torch.tensor([0.0, 1.0], requires_grad=True)
    loss = lambda_rank(s, torch.tensor([1.0, 0.0]))
    assert loss.item() == pytest.approx((1 - 1 / math.log2(3)) * math.log1p(math.e))
    loss.backward()
    assert s.grad[0] < 0 < s.grad[1]
    assert lambda_rank(s, torch.ones(2)).item() == 0


def test_valid_rollout_and_zero_variance(model, catalog):
    hist = histories([{"history": []}], catalog, 5)
    codes, old = sample_group(model, catalog, hist, 16)
    assert all(tuple(sid) in catalog.buckets for sid in codes.tolist())
    assert not old.requires_grad
    loss = group_loss(model, catalog, hist, codes, old, torch.zeros(16))
    loss.backward()
    assert loss.item() == 0 and torch.isfinite(model.start.grad).all()


def test_align_updates_and_rejects_duplicate_sid_scores(model, catalog):
    row = {
        "history": ["c"],
        "targets": ["e"],
        "predictions": [{"item": "a", "pctr": 0.5, "pcvr": 0.3}],
    }
    before = model.start.detach().clone()
    assert math.isfinite(align(model, catalog, [row], group=16))
    assert not torch.equal(model.start, before)
    row["predictions"] *= 2
    with pytest.raises(ValueError):
        align(model, catalog, [row])
