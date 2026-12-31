import json
import threading
from datetime import UTC, date, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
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


def test_platform_case_does_not_split_a_pass(monkeypatch):
    a, b = [f for f in FIXTURE["features"] if f["properties"]["datetime"].startswith("2025-11-07")]
    b = {**b, "properties": {**b["properties"], "platform": "SENTINEL-1C"}}
    (s,) = scenes_from(monkeypatch, [a, b])
    assert len(s.items) == 2 and s.platform == "sentinel-1c"


def test_different_orbits_do_not_merge(monkeypatch):
    a, b = [f for f in FIXTURE["features"] if f["properties"]["datetime"].startswith("2025-11-07")]
    b = {**b, "properties": {**b["properties"], "sat:relative_orbit": 91}}
    assert [len(s.items) for s in scenes_from(monkeypatch, [a, b])] == [1, 1]


def scene(days_before, orbit=18, area="hue"):
    t = datetime(2025, 11, 7, 22, 43, tzinfo=UTC) - timedelta(days=days_before, seconds=-20)
    return Scene(f"s{days_before}_{orbit}", area, t, "sentinel-1a", orbit, (f"i{days_before}",))


def fake_reads(monkeypatch, images):
    """images: {item id: (2, H, W)}. Returns the list of (item id, band) actually read."""
    read = []

    def read_band(href, *_):
        item, band = href.split(":")
        read.append((item, int(band)))
        return images[item][int(band)].copy()

    monkeypatch.setattr(
        sentinel, "_hrefs", lambda ids: [{"vv": f"{i}:0", "vh": f"{i}:1"} for i in ids]
    )
    monkeypatch.setattr(sentinel, "_read_band", read_band)
    return read


def vh(dark, rows=slice(0, 10)):
    """10x10 image seen only on `rows`; the first `dark` share of those pixels is water-dark."""
    seen = np.full((10, 10), 0.1, dtype="float32")[rows]
    seen.flat[: round(dark * seen.size)] = 0.001
    x = np.full((2, 10, 10), np.nan, dtype="float32")
    x[:, rows] = seen
    return x


def test_pick_reference_takes_least_dark_in_window(monkeypatch):
    target = scene(0)
    cands = [scene(11), scene(12), scene(24), scene(60), scene(61), scene(36, orbit=55)]
    # the ineligible ones are perfectly dry, so picking them would show
    dark = {"i0": 0.5, "i11": 0, "i12": 0.3, "i24": 0.1, "i60": 0.2, "i61": 0, "i36": 0}
    read = fake_reads(monkeypatch, {k: vh(v) for k, v in dark.items()})
    assert sentinel.pick_reference(target, cands, HUE) == scene(24)
    # the target is read in full, candidates only need VH
    assert sorted(read) == [("i0", 0), ("i0", 1), ("i12", 1), ("i24", 1), ("i60", 1)]


def test_pick_reference_caches_small_stats_per_target(monkeypatch):
    read = fake_reads(monkeypatch, {k: vh(0.1) for k in ("i0", "i3", "i12")})
    assert sentinel.pick_reference(scene(0), [scene(12)], HUE) == scene(12)
    stats = list(sentinel.CACHE.glob("s12_18-*.json"))
    assert [json.loads(p.read_text()) for p in stats] == [{"coverage": 1.0, "dark_share": 0.1}]
    assert not list(sentinel.CACHE.glob("s12_18-*.npy"))
    read.clear()
    assert sentinel.pick_reference(scene(0), [scene(12)], HUE) == scene(12)
    assert read == []
    # another target has another footprint: its stats must not be reused
    other = scene(-12)
    other = Scene("later", "hue", other.acquired, "sentinel-1a", 18, ("i3",))
    sentinel.pick_reference(other, [scene(12)], HUE)
    assert ("i12", 1) in read


def test_pick_reference_reads_candidates_in_parallel(monkeypatch):
    cands = [scene(12), scene(24), scene(36)]
    fake_reads(monkeypatch, {k: vh(0.1) for k in ("i0", "i12", "i24", "i36")})
    fake = sentinel._read_band
    together = threading.Barrier(3, timeout=5)

    def read_band(href, *args):
        if not href.startswith("i0:"):
            together.wait()
        return fake(href, *args)

    monkeypatch.setattr(sentinel, "_read_band", read_band)
    monkeypatch.setattr(sentinel.time, "sleep", lambda s: None)
    assert sentinel.pick_reference(scene(0), cands, HUE) is not None


def test_pick_reference_measures_over_the_target_footprint(monkeypatch):
    top, bottom = slice(0, 5), slice(5, 10)
    partly_dark = vh(0)
    partly_dark[1, top, :2] = 0.001  # 20% of the target's pixels
    elsewhere_dark = vh(0, rows=slice(0, 6))  # covers the target, extra row outside it
    elsewhere_dark[1, 5] = 0.001
    fake_reads(
        monkeypatch,
        {"i0": vh(0, top), "i12": partly_dark, "i24": elsewhere_dark, "i36": vh(0, bottom)},
    )
    assert sentinel.pick_reference(scene(0), [scene(12), scene(24), scene(36)], HUE) == scene(24)


def test_pick_reference_ignores_barely_covering_pass(monkeypatch):
    images = {"i0": vh(0), "i12": vh(0, slice(0, 8)), "i24": vh(0.2)}
    fake_reads(monkeypatch, images)
    assert sentinel.pick_reference(scene(0), [scene(12), scene(24)], HUE) == scene(24)


def test_pick_reference_none(monkeypatch):
    nothing = vh(0, slice(0, 0))
    fake_reads(monkeypatch, {"i0": vh(0), "i12": nothing})
    assert sentinel.pick_reference(scene(0), [], HUE) is None
    assert sentinel.pick_reference(scene(0), [scene(5), scene(24, orbit=55)], HUE) is None
    assert sentinel.pick_reference(scene(0), [scene(12)], HUE) is None


def test_pick_reference_none_when_target_has_no_image(monkeypatch):
    fake_reads(monkeypatch, {"i0": vh(0, slice(0, 0)), "i12": vh(0)})
    assert sentinel.pick_reference(scene(0), [scene(12)], HUE) is None


class Flaky(BaseHTTPRequestHandler):
    """Serves one file with range support; the first `failures` requests get a 503."""

    body = b""
    failures = 0

    def do_HEAD(self):
        self.reply(head=True)

    def do_GET(self):
        self.reply()

    def reply(self, head=False):
        cls = type(self)
        if cls.failures:
            cls.failures -= 1
            self.send_error(503)
            return
        data, status, start, end = cls.body, 200, "0", ""
        if rng := self.headers.get("Range"):
            start, end = rng.removeprefix("bytes=").split("-")
            data, status = data[int(start) : int(end) + 1 if end else None], 206
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(cls.body)}")
        self.end_headers()
        if not head:
            self.wfile.write(data)

    def log_message(self, format, *args):
        pass


def test_open_survives_a_transient_503(tmp_path):
    transform, shape = sentinel.grid(SMALL)
    tif = write_tif(tmp_path / "a.tif", np.full(shape, 0.2), transform.c, transform.f)
    Flaky.body, Flaky.failures = Path(tif).read_bytes(), 1
    server = ThreadingHTTPServer(("127.0.0.1", 0), Flaky)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/a.tif"
        out = sentinel._read_band(url, SMALL.epsg, transform, shape)
    finally:
        server.shutdown()
        server.server_close()
    assert Flaky.failures == 0 and np.allclose(out, 0.2)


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


def test_hrefs_given_by_the_caller_are_not_searched_again(tmp_path, monkeypatch):
    area = Area("t", "t", "t", (106.0, 16.0, 106.01, 16.01), 32648)
    scene = Scene("t_x", "t", datetime(2024, 9, 10, tzinfo=UTC), "s1a", 55, ("a",))
    monkeypatch.setattr(sentinel, "CACHE", tmp_path)

    def search(ids):
        raise AssertionError("searched")

    monkeypatch.setattr(sentinel, "_hrefs", search)
    monkeypatch.setattr(sentinel, "_read", lambda href, epsg, t, shape: np.ones(shape, "float32"))
    assert (sentinel.read_scene(scene, area, [{"vv": "v", "vh": "h"}]) == 1).all()


@pytest.mark.parametrize(
    ("message", "waits"),
    [
        ("503 Service Unavailable", [2, 4, 8]),
        ("Request rate limited or blocked.", [30, 60, 120]),
        ("HTTP Error 429: Too Many Requests", [30, 60, 120]),
        ("HTTP response code: 429", [30, 60, 120]),
        ("no item S1A_054290_rtc", [2, 4, 8]),
    ],
)
def test_a_rate_limit_is_waited_out_much_longer(monkeypatch, message, waits):
    slept: list[float] = []
    monkeypatch.setattr(sentinel.time, "sleep", slept.append)

    def fail():
        raise OSError(message)

    with pytest.raises(sentinel.ReadFailed):
        sentinel._retry(fail)
    assert slept == waits
