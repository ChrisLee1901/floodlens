import numpy as np
import pytest

from floodlens.metrics import (
    bootstrap_ci,
    confusion,
    flood_iou,
    macro_flood_iou,
    paired_bootstrap_ci,
)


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


def test_paired_bootstrap_draws_the_same_tiles_for_both():
    b = [tile(k, 31 - k) for k in range(1, 31)]
    better = [c.copy() for c in b]
    for c in better:  # one more hit in every tile, whatever its difficulty
        c[2, 0] -= 1
        c[2, 2] += 1
    ci = paired_bootstrap_ci(better, b, n=300)
    # every tile has 31 flood pixels, so each paired resample differs by exactly 1/31
    assert ci == pytest.approx((1 / 31, 1 / 31))
    lo, hi = bootstrap_ci(b, n=300) or (0, 0)
    assert hi - lo > 0.1  # an unpaired difference would carry this spread
    assert paired_bootstrap_ci(b, b, n=50) == (0, 0)


def test_paired_bootstrap_rejects_different_tile_counts():
    with pytest.raises(ValueError):
        paired_bootstrap_ci([tile(1, 1)], [tile(1, 1)] * 2)
    assert paired_bootstrap_ci([], []) is None


def test_macro_flood_iou_weighs_events_equally_and_skips_small_ones():
    big = np.stack([tile(9000, 1000)] * 3)  # IoU 0.9
    small = np.stack([tile(4000, 16000)] * 3)  # IoU 0.2, 12,000 flood pixels
    two_tiles = np.stack([tile(20_000, 0)] * 2)
    dry = np.stack([tile(3333, 0)] * 3)  # 9,999 flood pixels
    events = {"big": big, "small": small, "two_tiles": two_tiles, "dry": dry}
    assert macro_flood_iou(events) == pytest.approx(0.55)  # pooled would be 39/90
    assert macro_flood_iou({"edge": np.stack([tile(3334, 0)] * 3)}) == 1.0


def test_macro_flood_iou_counts_labelled_flood_not_predicted():
    false_alarms = np.stack([tile(0, 20_000)] * 3)
    assert np.isnan(macro_flood_iou({"a": false_alarms}))
    assert np.isnan(macro_flood_iou({}))
