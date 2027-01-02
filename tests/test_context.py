import hashlib
from dataclasses import replace
from datetime import date

import numpy as np
import pytest
import rasterio

from floodlens import context, sentinel
from floodlens.types import Area, Scene

AREA = Area("t", "t", "t", (105.0, 16.0, 105.003, 16.003), 32648)
SHAPE = sentinel.grid(AREA)[1]


@pytest.fixture(autouse=True)
def isolated_dirs(monkeypatch, tmp_path):
    monkeypatch.setattr(sentinel, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(context, "AUX", tmp_path / "aux")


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
    h, w = SHAPE
    cover = np.full(SHAPE, 10)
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
    masks = np.ones((len(context.SEASON_MONTHS), *SHAPE), dtype=bool)
    monkeypatch.setattr(context, "seasonal_masks", lambda area, year: masks)


def test_build_puts_layers_on_the_area_grid(monkeypatch, tmp_path):
    fake_catalog(monkeypatch, tmp_path)
    c = context.build(AREA, 2026)
    assert c.permanent.shape == c.cropland.shape == c.slope.shape == SHAPE
    assert c.seasonal.shape == (9, *SHAPE)
    assert c.permanent.all()
    assert c.cropland[:, :5].all() and not c.cropland[:, 5:].any()
    assert c.slope.dtype == np.uint8 and set(np.unique(c.slope[:, 2:-2])) <= {45, 46}


def test_slope_is_rounded_up_so_the_threshold_stays_exact():
    x = np.arange(4) * 10 * np.tan(np.radians(5.1))
    assert (context._slope(np.tile(x, (4, 1))) == 6).all()
    assert (context._slope(np.zeros((4, 4))) == 0).all()


def test_occurrence_of_50_is_not_permanent(monkeypatch, tmp_path):
    fake_catalog(monkeypatch, tmp_path, occurrence=50)
    assert not context.build(AREA, 2026).permanent.any()


@pytest.mark.parametrize("kw", [{"part": 0.5}, {"occurrence": 255}])
def test_missing_source_data_raises(monkeypatch, tmp_path, kw):
    fake_catalog(monkeypatch, tmp_path, **kw)
    with pytest.raises(context.MissingAux, match="aux_missing"):
        context.build(AREA, 2026)
    assert not list((tmp_path / "cache").glob("*static*"))


def test_sparse_layer_keeps_holes_as_nan(monkeypatch, tmp_path):
    fake_catalog(monkeypatch, tmp_path, part=0.5)
    out = context._sparse_layer(AREA, "jrc-gsw", "occurrence", context.Resampling.nearest)
    assert np.isnan(out[:, -1]).all() and (out[:, 0] == 80).all()
    monkeypatch.setattr(sentinel, "_search", lambda collection, **_: [])
    with pytest.raises(context.MissingAux, match="no jrc-gsw item"):
        context._sparse_layer(AREA, "jrc-gsw", "occurrence", context.Resampling.nearest)


def test_empty_catalog_raises(monkeypatch):
    monkeypatch.setattr(sentinel, "_search", lambda collection, **_: [])
    with pytest.raises(context.MissingAux, match="aux_missing"):
        context.build(AREA, 2026)


def published(monkeypatch, tmp_path, rule=None, sha=None):
    """Build a file, move it to a "release" and point a config at it."""
    with monkeypatch.context() as patch:
        fake_catalog(patch, tmp_path)
        if rule:
            patch.setattr(context, "RULE", rule)
        path = context.save(AREA, 2026, context.build(AREA, 2026))
    release = tmp_path / "release.npz"
    path.replace(release)
    config = tmp_path / "prebuilt.toml"
    sha = sha or hashlib.sha256(release.read_bytes()).hexdigest()
    config.write_text(f'[t.2026]\nurl = "{release.as_uri()}"\nsha256 = "{sha}"\n')
    return config, release


def test_load_downloads_the_prebuilt_file_once(monkeypatch, tmp_path):
    config, release = published(monkeypatch, tmp_path)
    monkeypatch.setattr(sentinel, "_search", None)  # load never touches the catalog
    c = context.load(AREA, 2026, config)
    assert c.seasonal.shape == (9, *SHAPE) and c.seasonal.dtype == bool and c.permanent.all()
    release.unlink()
    assert np.array_equal(context.load(AREA, 2026, config).slope, c.slope)


def test_load_rejects_a_bad_hash(monkeypatch, tmp_path):
    config, _ = published(monkeypatch, tmp_path, sha="0" * 64)
    with pytest.raises(context.MissingAux, match="SHA-256"):
        context.load(AREA, 2026, config)
    assert not list((tmp_path / "aux").iterdir())


def test_load_rejects_a_file_built_with_other_rules(monkeypatch, tmp_path):
    config, _ = published(monkeypatch, tmp_path, rule="old")
    with pytest.raises(context.MissingAux, match="rules"):
        context.load(AREA, 2026, config)


@pytest.mark.parametrize("area_year", [("t", 2027), ("u", 2026)])
def test_load_without_an_entry_raises(monkeypatch, tmp_path, area_year):
    config, _ = published(monkeypatch, tmp_path)
    area = Area(area_year[0], "t", "t", AREA.bbox, AREA.epsg)
    with pytest.raises(context.MissingAux, match="no entry"):
        context.load(area, area_year[1], config)


@pytest.mark.parametrize("change", [{"bbox": (105.0, 16.0, 105.004, 16.003)}, {"epsg": 32649}])
def test_load_rejects_a_file_built_for_another_grid(monkeypatch, tmp_path, change):
    config, _ = published(monkeypatch, tmp_path)
    with pytest.raises(context.MissingAux, match="another grid"):
        context.load(replace(AREA, **change), 2026, config)


def test_load_reports_a_failed_download(monkeypatch, tmp_path):
    config, release = published(monkeypatch, tmp_path)
    release.unlink()
    monkeypatch.setattr(sentinel.time, "sleep", lambda _: None)
    with pytest.raises(context.MissingAux, match="download"):
        context.load(AREA, 2026, config)


def scene(day):
    return Scene(f"s{day:%Y%m%d}", "t", day, "s1a", 18, (f"{day:%Y-%m-%d}",))  # type: ignore[arg-type]


def fake_passes(monkeypatch, days, dark_cols, fail=()):
    """One pass per day; dark_cols(day) leftmost columns are water-dark. Returns reads."""
    windows, read = [], []

    def find(area, start, end):
        windows.append((start, end))
        return [scene(d) for d in days if start <= d <= end]

    def read_vh(href, *_):
        if href in fail:
            raise sentinel.ReadFailed("read_failed: boom")
        read.append(href)
        vh = np.full(SHAPE, 0.1, dtype="float32")
        vh[:, : dark_cols(date.fromisoformat(href))] = 0.001
        return vh

    monkeypatch.setattr(sentinel, "find_scenes", find)
    monkeypatch.setattr(sentinel, "_hrefs", lambda ids: [{"vh": i} for i in ids])
    monkeypatch.setattr(sentinel, "_read", read_vh)
    monkeypatch.setattr(context, "_day", lambda s: s.acquired)
    return windows, read


# one pass in the middle of every month of the two seasons before 2026
MID = [date(y - (m == 12), m, 15) for y in (2024, 2025) for m in context.SEASON_MONTHS]


def test_window_is_the_month_plus_five_days_each_side():
    # December is only used on 20-31: from the 15th, so November floods stay out
    assert context.month_window(2025, 12) == (date(2024, 12, 15), date(2025, 1, 5))
    assert context.month_window(2024, 2) == (date(2024, 1, 27), date(2024, 3, 5))
    assert context.month_window(2025, 8) == (date(2025, 7, 27), date(2025, 9, 5))


def test_one_mask_per_month_at_30_percent(monkeypatch):
    # ten January passes (5 per year): column 0 dark in 3 of them, column 1 in 2
    jan = [date(y, 1, d) for y in (2024, 2025) for d in (7, 11, 15, 19, 23)]
    dark = {d: 2 if i < 2 else 1 if i == 2 else 0 for i, d in enumerate(jan)}
    others = [d for d in MID if d.month != 1]
    windows, _ = fake_passes(monkeypatch, sorted(jan + others), lambda d: dark.get(d, 0))
    masks = context.seasonal_masks(AREA, 2026)
    assert windows == [
        (date(2023, 12, 15), date(2024, 9, 5)),
        (date(2024, 12, 15), date(2025, 9, 5)),
    ]
    january = masks[context.SEASON_MONTHS.index(1)]
    assert january[:, 0].all() and not january[:, 1:].any()
    assert not masks[context.SEASON_MONTHS.index(3)].any()


def test_pass_near_a_month_boundary_counts_for_both(monkeypatch):
    days = [*MID, date(2024, 3, 3), date(2025, 3, 3)]
    fake_passes(monkeypatch, sorted(days), lambda d: 3 if d.day == 3 else 0)
    masks = context.seasonal_masks(AREA, 2026)
    for month in (2, 3):
        assert masks[context.SEASON_MONTHS.index(month)][:, :3].all()
    assert not masks[context.SEASON_MONTHS.index(4)].any()


def test_a_month_without_a_pass_in_one_year_raises(monkeypatch):
    fake_passes(monkeypatch, [d for d in MID if d != date(2025, 6, 15)], lambda d: 0)
    with pytest.raises(context.MissingAux, match="2025-06"):
        context.seasonal_masks(AREA, 2026)


def test_a_failed_read_resumes_from_the_passes_already_read(monkeypatch):
    fake_passes(monkeypatch, MID, lambda d: 0, fail={"2025-08-15"})
    with pytest.raises(sentinel.ReadFailed):
        context.seasonal_masks(AREA, 2026)
    _, read = fake_passes(monkeypatch, MID, lambda d: 0)
    context.seasonal_masks(AREA, 2026)
    assert "2025-08-15" in read and len(read) < len(MID) / 2


def test_read_band_leaves_uncovered_pixels_nan(tmp_path):
    transform, shape = sentinel.grid(AREA)
    href = raster(tmp_path / "half.tif", 7, part=0.5)
    out = sentinel._read_band(href, AREA.epsg, transform, shape)
    assert np.isnan(out[:, -1]).all() and (out[:, 0] == 7).all()
