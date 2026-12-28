import csv
from datetime import UTC, datetime
from pathlib import Path

import pytest
from rasterio.warp import transform_bounds

from floodlens import dry, sentinel
from floodlens.types import Scene

AREAS = sentinel.load_areas()
VN_TEST = dry.vn_test_bounds()


def scene(area, year, month, day, orbit=18):
    t = datetime(year, month, day, 11, tzinfo=UTC)
    return Scene(f"{area}_{t:%Y%m%dT%H%M}_{orbit}", area, t, "s1a", orbit, ("i",))


def passes(area, year):
    """A pass every 12 days, November of the year before to 30 June."""
    days = [(year - 1, 11, 20), (year - 1, 12, 2), (year - 1, 12, 14), (year - 1, 12, 26)]
    days += [(year, m, d) for m in (1, 2, 3, 4, 5, 6) for d in (2, 14, 26)]
    return [scene(area, *d) for d in days]


OK = {"s1_coverage": 1.0, "gfm_valid_share": 0.7, "gfm_flood_share": 0.0}


def test_one_pass_per_month_nearest_mid_month():
    got = dry.pick(passes("quang-nam", 2025), 2025, 3, lambda s: OK)
    assert [(s.acquired.month, s.acquired.day) for s, _ in got] == [(1, 14), (2, 14), (6, 14)]
    got = dry.pick(passes("le-thuy", 2026), 2026, 2, lambda s: OK)
    assert [s.acquired.month for s, _ in got] == [1, 6]


@pytest.mark.parametrize(
    "bad",
    [{"gfm_flood_share": 0.0051}, {"s1_coverage": 0.89}, {"gfm_valid_share": 0.49}],
)
def test_flooded_or_unverifiable_passes_are_dropped(bad):
    def check(s):
        return {**OK, **bad} if s.acquired.day == 14 else OK

    got = dry.pick(passes("quang-nam", 2025), 2025, 2, check)
    assert all(s.acquired.day != 14 for s, _ in got) and len(got) == 2


def test_a_pass_needs_an_earlier_pass_of_its_orbit():
    lone = scene("quang-nam", 2025, 1, 15, orbit=91)
    got = dry.pick([*passes("quang-nam", 2025), lone], 2025, 2, lambda s: OK)
    assert lone not in [s for s, _ in got]


def test_no_acceptable_pass_raises():
    with pytest.raises(ValueError, match="no dry pass"):
        dry.pick(passes("quang-nam", 2025), 2025, 2, lambda s: {**OK, "gfm_flood_share": 1.0})


def test_counts_and_no_hue_in_dry_train():
    assert dry.TRAIN == {"quang-nam": 3, "quang-ngai": 3, "le-thuy": 2}
    assert dry.EVAL == dict.fromkeys(AREAS, 2)


def intersects_vn_test(area, row, col):
    transform, _ = sentinel.grid(area)
    x0, y1 = transform @ (col, row)
    x1, y0 = transform @ (col + 1024, row + 1024)
    w, s, e, n = transform_bounds(f"EPSG:{area.epsg}", "EPSG:4326", x0, y0, x1, y1)
    return any(w < c and e > a and s < d and n > b for a, b, c, d in VN_TEST)


@pytest.mark.parametrize("area", dry.TRAIN)
def test_no_dry_train_tile_touches_vn_test(area):
    tiles = dry.train_windows(AREAS[area], VN_TEST)
    assert len(VN_TEST) == 25 and tiles
    assert not any(intersects_vn_test(AREAS[area], r, c) for r, c in tiles)


def test_hue_is_refused_and_overlapping_tiles_are_removed():
    with pytest.raises(ValueError, match="hue"):
        dry.train_windows(AREAS["hue"], VN_TEST)
    q = AREAS["quang-nam"]
    assert dry.train_windows(q, [q.bbox]) == []


def test_committed_passes_match_the_rules():
    with Path("data/dry_passes.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    count = {}
    for r in rows:
        count[r["set"], r["area"]] = count.get((r["set"], r["area"]), 0) + 1
        year, month = r["acquired"][:4], int(r["acquired"][5:7])
        assert year == {"dry_train": "2025", "dry_eval": "2026"}[r["set"]] and month in (1, 2, 6)
        assert float(r["gfm_flood_share"]) <= dry.MAX_FLOOD_SHARE
    assert count == {
        **{("dry_train", a): n for a, n in dry.TRAIN.items()},
        **{("dry_eval", a): n for a, n in dry.EVAL.items()},
    }
