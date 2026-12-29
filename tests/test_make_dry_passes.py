import make_dry_passes
import numpy as np
import pytest
from fetch_gfm import NoGfmItem

from floodlens import sentinel


def check(monkeypatch, fetched):
    def fetch(scene, area):
        if isinstance(fetched, Exception):
            raise fetched
        return fetched

    monkeypatch.setattr(sentinel, "coverage", lambda scene, area: 1.0)
    monkeypatch.setattr(make_dry_passes, "fetch", fetch)
    scene = type("S", (), {"id": "s"})()
    return make_dry_passes.check(scene, None)  # type: ignore[arg-type]


def test_shares_are_footprint_over_grid_and_judged_over_footprint(monkeypatch):
    flood = np.array([[1, 0, 255, 255]], dtype="uint8")
    footprint = np.array([[True, True, True, False]])
    stats = check(monkeypatch, (flood, footprint))
    assert stats == {
        "s1_coverage": 1.0,
        "gfm_footprint_share": 0.75,
        "gfm_valid_share": pytest.approx(2 / 3),
        "gfm_flood_share": 0.5,
    }


def test_only_a_missing_item_skips_a_date(monkeypatch):
    assert check(monkeypatch, NoGfmItem("none"))["gfm_footprint_share"] == 0
    with pytest.raises(sentinel.ReadFailed):
        check(monkeypatch, sentinel.ReadFailed("timeout"))
