from datetime import date

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from floodlens import context, sentinel
from floodlens.types import Area, Scene

AREA = Area("t", "t", "t", (105.0, 16.0, 105.003, 16.003), 32648)


@pytest.fixture(autouse=True)
def isolated_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(sentinel, "CACHE", tmp_path / "cache")


def raster(path, data, dtype="uint8", nodata=None, part=1.0):
    """A raster over the area's grid; `part` < 1 leaves the east side uncovered."""
    transform, (h, w) = sentinel.grid(AREA)
    data = np.broadcast_to(data, (h, w)).astype(dtype)[:, : int(w * part)]
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=h,
        width=data.shape[1],
        count=1,
        dtype=dtype,
        crs="EPSG:32648",
        transform=transform,
        nodata=nodata,
    ) as dst:
        dst.write(data, 1)
    return str(path)


def fake_catalog(monkeypatch, tmp_path, part=1.0, occurrence=80):
    _, (h, w) = sentinel.grid(AREA)
    cover = np.full((h, w), 10)
    cover[:, :5] = 40
    ramp = np.arange(w) * 10.0  # 10 m up every 10 m east: 45 degrees
    hrefs = {
        "jrc-gsw": ("occurrence", raster(tmp_path / "jrc.tif", occurrence, part=part)),
        "esa-worldcover": ("map", raster(tmp_path / "wc.tif", cover)),
        "cop-dem-glo-30": ("data", raster(tmp_path / "dem.tif", ramp, "float32")),
    }

    def search(collection, **_):
        asset, href = hrefs[collection]
        return [{"id": "ESA_WorldCover_2021", "assets": {asset: {"href": href}}}]

    monkeypatch.setattr(sentinel, "_search", search)
    monkeypatch.setattr(context, "_sign", lambda collection, hrefs: hrefs)
    monkeypatch.setattr(context, "seasonal_mask", lambda area, year: np.ones((h, w), dtype=bool))


def test_load_builds_layers_on_the_area_grid(monkeypatch, tmp_path):
    fake_catalog(monkeypatch, tmp_path)
    c = context.load(AREA, 2026)
    _, shape = sentinel.grid(AREA)
    assert c.permanent.shape == c.cropland.shape == c.slope.shape == c.seasonal.shape == shape
    assert c.permanent.all()
    assert c.cropland[:, :5].all() and not c.cropland[:, 5:].any()
    assert np.allclose(c.slope[:, 2:-2], 45, atol=0.5)
    # second call comes from the cache
    monkeypatch.setattr(sentinel, "_search", None)
    assert np.array_equal(context.load(AREA, 2026).cropland, c.cropland)


def test_occurrence_of_50_is_not_permanent(monkeypatch, tmp_path):
    fake_catalog(monkeypatch, tmp_path, occurrence=50)
    assert not context.load(AREA, 2026).permanent.any()


@pytest.mark.parametrize("kw", [{"part": 0.5}, {"occurrence": 255}])
def test_missing_aux_data_raises(monkeypatch, tmp_path, kw):
    fake_catalog(monkeypatch, tmp_path, **kw)
    with pytest.raises(context.MissingAux, match="aux_missing"):
        context.load(AREA, 2026)
    assert not list((tmp_path / "cache").glob("*.npz"))


def test_empty_catalog_raises(monkeypatch):
    monkeypatch.setattr(sentinel, "_search", lambda collection, **_: [])
    with pytest.raises(context.MissingAux, match="aux_missing"):
        context.load(AREA, 2026)


def fake_passes(monkeypatch, dark_by_pass):
    """dark_by_pass[i]: number of leftmost columns that are water-dark in pass i."""
    _, shape = sentinel.grid(AREA)
    windows = []

    def find(area, start, end):
        windows.append((start, end))
        return [
            Scene(f"s{i}_{start.year}", "t", None, "s1a", 18, (str(i),))  # type: ignore[arg-type]
            for i in range(len(dark_by_pass))
        ]

    def read(href, *_):
        vh = np.full(shape, 0.1, dtype="float32")
        vh[:, : dark_by_pass[int(href)]] = 0.001
        return vh

    monkeypatch.setattr(sentinel, "find_scenes", find)
    monkeypatch.setattr(sentinel, "_hrefs", lambda ids: [{"vh": i} for i in ids])
    monkeypatch.setattr(sentinel, "_read", read)
    return windows


def test_seasonal_is_dark_in_at_least_30_percent_of_passes(monkeypatch):
    # column 0 dark in 3 of 10 passes, column 1 in 2
    windows = fake_passes(monkeypatch, [2, 2, 1, 0, 0, 0, 0, 0, 0, 0])
    mask = context.seasonal_mask(AREA, 2026)
    assert windows == [
        (date(2023, 12, 20), date(2024, 8, 31)),
        (date(2024, 12, 20), date(2025, 8, 31)),
    ]
    assert mask[:, 0].all() and not mask[:, 1:].any()


def test_seasonal_without_passes_raises(monkeypatch):
    fake_passes(monkeypatch, [])
    with pytest.raises(context.MissingAux, match="aux_missing"):
        context.seasonal_mask(AREA, 2026)


def test_read_band_leaves_uncovered_pixels_nan(tmp_path):
    transform, shape = sentinel.grid(AREA)
    href = raster(tmp_path / "half.tif", 7, part=0.5)
    out = sentinel._read_band(href, AREA.epsg, transform, shape)
    assert np.isnan(out[:, -1]).all() and (out[:, 0] == 7).all()
    with rasterio.open(href) as src:
        assert src.transform == from_origin(transform.c, transform.f, 10, 10)
