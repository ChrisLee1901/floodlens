from datetime import UTC, datetime

import fetch_gfm
import numpy as np
import pytest

from floodlens import sentinel
from floodlens.types import Area, Scene

AREA = Area("t", "t", "t", (105.0, 16.0, 105.003, 16.003), 32648)
SCENE = Scene("t_1", "t", datetime(2025, 1, 5, 11, 0, tzinfo=UTC), "s1a", 18, ("i",))


@pytest.fixture(autouse=True)
def isolated_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(sentinel, "CACHE", tmp_path / "cache")


def rows(*values):
    """Grid-sized raster: row i is values[i], the rest has no data."""
    out = np.full(sentinel.grid(AREA)[1], np.nan, dtype="float32")
    for i, v in enumerate(values):
        out[i] = v
    return out


def test_slices_merge_and_exclusion_mask_is_not_judged(monkeypatch):
    nan = np.nan
    layers = {
        "flood-a": rows(1, 0, nan, nan, 0),
        "excl-a": rows(0, 0, nan, nan, 1),  # row 4 is inside the footprint but never assessed
        "flood-b": rows(0, nan, 0, nan, nan),
        "excl-b": rows(0, nan, 0, nan, nan),
    }
    hrefs = [("flood-a", "excl-a"), ("flood-b", "excl-b")]
    monkeypatch.setattr(fetch_gfm, "_hrefs", lambda scene, area: hrefs)
    monkeypatch.setattr(sentinel, "_read", lambda href, *_: layers[href])
    flood, footprint = fetch_gfm.fetch(SCENE, AREA)
    assert flood.dtype == np.uint8
    assert [np.unique(flood[i]).tolist() for i in range(5)] == [[1], [0], [0], [255], [255]]
    assert [bool(footprint[i].all()) for i in range(5)] == [True, True, True, False, True]
    assert not footprint[3].any()
    cached_flood, cached_footprint = fetch_gfm.fetch(SCENE, AREA)
    assert np.array_equal(cached_flood, flood) and np.array_equal(cached_footprint, footprint)


def test_no_gfm_item_raises_its_own_error(monkeypatch):
    monkeypatch.setattr(fetch_gfm, "_hrefs", lambda scene, area: [])
    with pytest.raises(fetch_gfm.NoGfmItem):
        fetch_gfm.fetch(SCENE, AREA)
