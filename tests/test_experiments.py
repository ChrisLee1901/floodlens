import numpy as np
import pytest

from floodlens.experiments import counted_events, paired_event_ci, verdict
from floodlens.metrics import FLOOD, macro_flood_iou


def event(hit: int, missed: int = 0, tiles: int = 3) -> np.ndarray:
    """Stack of equal tiles, each with `hit` flood pixels found and `missed` called background."""
    t = np.zeros((tiles, 4, 4), dtype="int64")
    t[:, FLOOD, FLOOD] = hit
    t[:, FLOOD, 0] = missed
    return t


def test_event_without_enough_flood_is_left_out_not_counted_as_zero():
    per_event = {
        "z": event(3000, 1000),
        "a": event(4000),
        "small": event(0, 100),
        "few": event(9000, tiles=2),
    }
    assert counted_events(per_event) == ["a", "z"]
    assert macro_flood_iou(per_event) == pytest.approx((0.75 + 1.0) / 2)


def test_identical_models_differ_by_zero():
    m = {"a": event(3000, 1000), "b": event(4000), "c": event(2000, 2000)}
    assert macro_flood_iou(m) - macro_flood_iou(m) == 0
    assert paired_event_ci(m, m) == (0.0, 0.0)


def test_ci_resamples_counted_activations_paired_and_is_a_minus_b():
    # every activation gains exactly 0.25, so each paired draw gives 0.25
    new = {"a": event(4000), "b": event(3000, 1000), "small": event(0, 100)}
    old = {"a": event(3000, 1000), "b": event(2000, 2000), "small": event(100)}
    assert paired_event_ci(new, old) == pytest.approx((0.25, 0.25))
    assert paired_event_ci(old, new) == pytest.approx((-0.25, -0.25))


def test_ci_level_widens_and_is_reproducible():
    new = {"a": event(4000), "b": event(4000), "c": event(4000)}
    old = {"a": event(4000), "b": event(3000, 1000), "c": event(1000, 3000)}
    narrow = paired_event_ci(new, old, level=0.5)
    wide = paired_event_ci(new, old, level=0.99)
    assert wide[0] <= narrow[0] < narrow[1] <= wide[1]
    assert paired_event_ci(new, old) == paired_event_ci(new, old)


@pytest.mark.parametrize(
    "other",
    [
        {"b": event(4000)},  # another activation
        {"a": event(4000, tiles=4)},  # another tile count
        {"a": event(5000)},  # same count, other labels
    ],
)
def test_ci_rejects_unpaired_inputs(other):
    with pytest.raises(ValueError):
        paired_event_ci({"a": event(4000)}, other)


def test_ci_rejects_inputs_with_nothing_to_count():
    with pytest.raises(ValueError):
        paired_event_ci({"a": event(1)}, {"a": event(1)})


@pytest.mark.parametrize(
    ("diff", "lo", "dry_new", "dry_old", "expected"),
    [
        (0.02, 0.005, 0.03, 0.03, "keep"),
        (0.009, 0.005, 0.03, 0.03, "drop"),
        (0.01, 0.005, 0.03, 0.03, "keep"),
        (0.51 - 0.50, 0.005, 0.03, 0.03, "keep"),
        (0.02, 0.0, 0.03, 0.03, "drop"),
        (0.02, 0.005, 0.051, 0.049, "drop"),
        (0.02, 0.005, 0.05, 0.04, "keep"),  # rise of exactly 0.01
        (0.02, 0.005, 0.035, 0.02, "drop"),  # under 5 % but rises too much
        (0.02, 0.005, 0.07, 0.08, "keep"),
        (0.02, 0.005, 0.08, 0.08, "keep"),
        (0.02, 0.005, 0.081, 0.08, "drop"),
    ],
)
def test_verdict(diff, lo, dry_new, dry_old, expected):
    assert verdict(diff, (lo, 0.1), dry_new, dry_old) == expected
