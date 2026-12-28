import numpy as np
import pytest

from floodlens.metrics import bootstrap_ci, confusion, flood_iou


def test_flood_iou_ignores_255():
    label = np.array([2, 2, 0, 1, 255, 255])
    pred = np.array([2, 0, 2, 1, 2, 0])
    c = confusion(pred, label)
    assert c.sum() == 4 and c[2, 0] == 1 and c[0, 2] == 1  # rows label, columns prediction
    assert flood_iou(c) == pytest.approx(1 / 3)


def test_flood_iou_none_without_any_flood():
    assert flood_iou(confusion(np.array([0, 1]), np.array([0, 1]))) is None


def test_confusion_rejects_missing_or_unknown_predictions_where_labelled():
    # dropping them would let a model skip the pixels it finds hard
    with pytest.raises(ValueError):
        confusion(np.array([255, 2]), np.array([2, 2]))
    with pytest.raises(ValueError):
        confusion(np.array([4]), np.array([0]))
    assert confusion(np.array([255, 2]), np.array([255, 2])).sum() == 1


def tile(tp, fp):
    return confusion(np.array([2] * (tp + fp)), np.array([2] * tp + [0] * fp))


def test_bootstrap_ci_resamples_tiles_and_is_seeded():
    tiles = [tile(9, 1), tile(1, 9), tile(5, 5), tile(8, 2)]
    ci = bootstrap_ci(tiles, n=500, seed=0)
    assert ci is not None and ci == bootstrap_ci(tiles, n=500, seed=0)
    lo, hi = ci
    assert 0.1 <= lo < 23 / 40 < hi <= 0.9
    # with only 4 tiles two seeds can share percentiles, so compare on more of them
    many = [tile(k, 31 - k) for k in range(1, 31)]
    assert bootstrap_ci(many, n=500, seed=0) != bootstrap_ci(many, n=500, seed=1)
    # one tile repeated: no spread between tiles, however many pixels it has
    assert bootstrap_ci([tile(9, 1)] * 3, n=100) == pytest.approx((0.9, 0.9))


def test_bootstrap_ci_none_without_flood():
    assert bootstrap_ci([tile(0, 0)], n=10) is None
    assert bootstrap_ci([], n=10) is None
