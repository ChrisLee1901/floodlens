import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
import rasterio
import rasterio.warp
from rasterio.transform import from_origin

from floodlens import sentinel
from floodlens.types import Area, Scene

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "stac_hue.json").read_text("utf-8"))
HUE = Area("hue", "Đồng bằng Huế", "Hue plain", (107.37, 16.29, 107.77, 16.65), 32648)


@pytest.fixture(autouse=True)
def isolated_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(sentinel, "CACHE", tmp_path / "cache")


def scenes_from(monkeypatch, features):
    monkeypatch.setattr(sentinel, "_search", lambda **_: features)
    return sentinel.find_scenes(HUE, date(2025, 10, 20), date(2025, 11, 9))


def test_slices_of_one_pass_merge(monkeypatch):
    scenes = scenes_from(monkeypatch, FIXTURE["features"])
    s = next(s for s in scenes if s.id == "hue_20251107T2243_18")
    assert len(s.items) == 2
    assert s.acquired == datetime(2025, 11, 7, 22, 43, 1, 694038, tzinfo=UTC)
    assert (s.platform, s.relative_orbit, s.area) == ("sentinel-1c", 18, "hue")
    assert sum(len(x.items) for x in scenes) == len(FIXTURE["features"])
    assert [x.acquired for x in scenes] == sorted(x.acquired for x in scenes)


def test_different_orbits_do_not_merge(monkeypatch):
    a, b = [f for f in FIXTURE["features"] if f["properties"]["datetime"].startswith("2025-11-07")]
    b = {**b, "properties": {**b["properties"], "sat:relative_orbit": 91}}
    assert [len(s.items) for s in scenes_from(monkeypatch, [a, b])] == [1, 1]


def scene(days_before, orbit=18, area="hue"):
    t = datetime(2025, 11, 7, 22, 43, tzinfo=UTC) - timedelta(days=days_before, seconds=-20)
    return Scene(f"s{days_before}_{orbit}", area, t, "sentinel-1a", orbit, (f"i{days_before}",))


def fake_reads(monkeypatch, images):
    monkeypatch.setattr(sentinel, "read_scene", lambda s, area: images[s.id])


def vh(dark, valid=1.0):
    """10x10 image: the first `dark` share is water-dark, the last 1-`valid` share is missing."""
    x = np.full((2, 10, 10), 0.1, dtype="float32")
    x[1].flat[: int(dark * 100)] = 0.001
    x.reshape(2, -1)[:, int(valid * 100) :] = np.nan
    return x


def test_pick_reference_takes_least_dark_in_window(monkeypatch):
    target = scene(0)
    cands = [scene(11), scene(12), scene(24), scene(60), scene(61), scene(36, orbit=55)]
    # the ineligible ones are perfectly dry, so picking them would show
    fake_reads(
        monkeypatch,
        {
            "s11_18": vh(0),
            "s12_18": vh(0.3),
            "s24_18": vh(0.1),
            "s60_18": vh(0.2),
            "s61_18": vh(0),
            "s36_55": vh(0),
        },
    )
    assert sentinel.pick_reference(target, cands, HUE) == scene(24)


def test_pick_reference_ignores_barely_covered_pass(monkeypatch):
    fake_reads(monkeypatch, {"s12_18": vh(0, valid=0.05), "s24_18": vh(0.2)})
    assert sentinel.pick_reference(scene(0), [scene(12), scene(24)], HUE) == scene(24)


def test_pick_reference_none(monkeypatch):
    fake_reads(monkeypatch, {"s12_18": vh(0, valid=0)})
    assert sentinel.pick_reference(scene(0), [], HUE) is None
    assert sentinel.pick_reference(scene(0), [scene(5), scene(24, orbit=55)], HUE) is None
    assert sentinel.pick_reference(scene(0), [scene(12)], HUE) is None


SMALL = Area("t", "t", "t", (107.580, 16.470, 107.584, 16.473), 32648)


def write_tif(path, data, left, top, crs="EPSG:32648"):
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=data.shape[0],
        width=data.shape[1],
        count=1,
        dtype="float32",
        crs=crs,
        transform=from_origin(left, top, 10, 10),
        nodata=-32768,
    ) as dst:
        dst.write(data.astype("float32"), 1)
    return str(path)


def test_grid_is_10m_and_covers_the_bbox():
    transform, (h, w) = sentinel.grid(SMALL)
    assert (transform.a, transform.e) == (10, -10)
    assert transform.c % 10 == 0 and transform.f % 10 == 0
    left, bottom, right, top = rasterio.warp.transform_bounds(
        "EPSG:4326", "EPSG:32648", *SMALL.bbox
    )
    assert transform.c <= left and transform.c + w * 10 >= right
    assert transform.f >= top and transform.f - h * 10 <= bottom


def test_read_scene_mosaics_slices_without_gap(monkeypatch, tmp_path):
    transform, (h, w) = sentinel.grid(SMALL)
    left, top = transform.c, transform.f
    cut = h // 2
    # north slice stops at `cut` then has nodata; south slice starts at `cut`; east 5 columns absent
    north = np.full((cut + 3, w - 5), 0.2)
    north[cut:] = -32768
    south = np.full((h - cut, w - 5), 0.4)
    hrefs = []
    for name, data, y in [("n", north, top), ("s", south, top - cut * 10)]:
        path = write_tif(tmp_path / f"{name}.tif", data, left, y)
        hrefs.append({"vv": path, "vh": path})
    monkeypatch.setattr(sentinel, "_hrefs", lambda ids: hrefs)

    out = sentinel.read_scene(scene(0, area="t"), SMALL)

    assert out.shape == (2, h, w) and out.dtype == np.float32
    assert np.isnan(out[:, :, w - 5 :]).all()
    assert np.allclose(out[:, :cut, : w - 5], 0.2) and np.allclose(out[:, cut:, : w - 5], 0.4)

    monkeypatch.setattr(sentinel, "_hrefs", lambda ids: pytest.fail("second read must use cache"))
    np.testing.assert_array_equal(sentinel.read_scene(scene(0, area="t"), SMALL), out)


def test_read_failure_retries_with_backoff_then_read_failed(monkeypatch):
    sleeps, calls = [], []
    monkeypatch.setattr(sentinel.time, "sleep", sleeps.append)
    monkeypatch.setattr(sentinel, "_hrefs", lambda ids: [{"vv": "missing", "vh": "missing"}])
    real = sentinel._read_band

    def counting(href, *args):
        calls.append(href)
        return real(href, *args)

    monkeypatch.setattr(sentinel, "_read_band", counting)
    with pytest.raises(sentinel.ReadFailed, match="read_failed"):
        sentinel.read_scene(scene(0, area="t"), SMALL)
    assert sorted(set(sleeps)) == [2, 4, 8]
    assert len(calls) == 8  # (1 try + 3 retries) x 2 bands
    assert not list(sentinel.CACHE.glob("*.npy"))


def test_token_is_renewed_under_five_minutes(monkeypatch):
    fetched = []

    def fake_fetch():
        fetched.append(1)
        life = timedelta(minutes=4 if len(fetched) == 1 else 60)
        return f"t{len(fetched)}", datetime.now(UTC) + life

    monkeypatch.setattr(sentinel, "_fetch_token", fake_fetch)
    monkeypatch.setattr(sentinel, "_cached_token", None)
    assert [sentinel._token(), sentinel._token(), sentinel._token()] == ["t1", "t2", "t2"]


def test_areas_config_covers_the_anchors():
    areas = sentinel.load_areas()
    anchors = {
        "hue": (107.58, 16.47),
        "quang-nam": (108.25, 15.88),
        "quang-ngai": (108.80, 15.12),
        "le-thuy": (106.79, 17.22),
    }
    assert set(areas) == set(anchors)
    for key, (x, y) in anchors.items():
        a = areas[key]
        assert a.bbox[0] < x < a.bbox[2] and a.bbox[1] < y < a.bbox[3]
        assert a.epsg == (32648 if x < 108 else 32649)
        _, (h, w) = sentinel.grid(a)
        assert 3800 < h < 4500 and 3800 < w < 4500


@pytest.mark.network
def test_real_hue_window():
    area = Area("hue", "Huế", "Hue", (107.56, 16.45, 107.60, 16.49), 32648)
    scenes = sentinel.find_scenes(area, date(2025, 11, 7), date(2025, 11, 7))
    assert [s.relative_orbit for s in scenes] == [18]
    x = sentinel.read_scene(scenes[0], area)
    vv = x[0][np.isfinite(x[0])]
    median = float(10 * np.log10(np.median(vv)))
    print(f"{x.shape} valid {vv.size / x[0].size:.3f} median VV {median:.2f} dB")
    assert -20 <= median <= 0
