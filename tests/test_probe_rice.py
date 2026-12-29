from datetime import UTC, datetime

import numpy as np
import probe_rice
import pytest

from floodlens.context import Context


def context(shape, cropland, seasonal=False):
    return Context(
        permanent=np.zeros(shape, bool),
        cropland=np.broadcast_to(cropland, shape).copy(),
        slope=np.zeros(shape, "uint8"),
        seasonal=np.full((9, *shape), seasonal),
    )


def test_passes_are_the_locked_dry_eval_rows():
    scenes = probe_rice.passes()
    assert len(scenes) == 8
    assert {s.acquired.year for s in scenes} == {2026}
    assert scenes[0].id == "hue_20260115T1056_55"
    assert len(scenes[0].items) == 2


def test_raw_counts_flood_on_valid_cropland_and_final_drops_the_seasonal():
    shape = (40, 40)
    flood = np.zeros(shape, bool)
    flood[:10, :10] = True  # cropland
    flood[:10, 30:] = True  # not cropland
    cropland = np.zeros(shape, bool)
    cropland[:, :20] = True
    ctx = context(shape, cropland)
    ctx.permanent[20:22, :20] = True  # 40 cropland pixels of permanent water do not count
    valid = np.ones(shape, bool)
    valid[39] = False  # 20 cropland pixels without an image do not count either
    day = datetime(2026, 1, 15, tzinfo=UTC).date()
    n = 800 - 40 - 20
    got = probe_rice.count(probe_rice.one_hot(flood), ctx, day, valid)
    assert got == {"cropland": n, "raw": 100, "final": 100}
    ctx.seasonal[1, :5] = True  # January
    got = probe_rice.count(probe_rice.one_hot(flood), ctx, day, valid)
    assert got == {"cropland": n, "raw": 100, "final": 50}


def test_rates_are_pooled_over_passes_not_averaged():
    rows = [
        {"cropland": 100, "raw": 10, "final": 0},
        {"cropland": 900, "raw": 10, "final": 5},
    ]
    assert probe_rice.pooled(rows) == {
        "cropland": 1000,
        "raw": 20,
        "final": 5,
        "dry_fp_raw": pytest.approx(0.02),
        "dry_fp_final": pytest.approx(0.005),
    }


def test_no_valid_cropland_is_not_a_zero_rate():
    got = probe_rice.pooled([{"cropland": 0, "raw": 0, "final": 0}])
    assert got["dry_fp_raw"] is None
