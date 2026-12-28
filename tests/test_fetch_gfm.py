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


def test_slices_merge_and_nodata_stays_255(monkeypatch):
    _, shape = sentinel.grid(AREA)
    a = np.full(shape, np.nan, dtype="float32")
    b = a.copy()
    a[0], a[1] = 1, 0
    b[0], b[2] = 0, 0
    monkeypatch.setattr(fetch_gfm, "_hrefs", lambda scene, area: ["a", "b"])
    monkeypatch.setattr(sentinel, "_read", lambda href, *_: {"a": a, "b": b}[href])
    out = fetch_gfm.fetch(SCENE, AREA)
    assert out.dtype == np.uint8
    assert [np.unique(out[i]).tolist() for i in range(4)] == [[1], [0], [0], [255]]


def test_no_gfm_item_raises(monkeypatch):
    monkeypatch.setattr(fetch_gfm, "_hrefs", lambda scene, area: [])
    with pytest.raises(sentinel.ReadFailed):
        fetch_gfm.fetch(SCENE, AREA)
