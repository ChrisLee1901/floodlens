import hashlib
import io
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pytest
from rasterio.warp import Resampling

from floodlens import aux_layers, context, sentinel
from floodlens.preprocess import COVER, DB_RANGE, dequantize, quantize
from floodlens.types import Area, Scene

AREA = Area("t", "t", "t", (106.0, 16.0, 106.01, 16.01), 32648)
BEFORE = date(2024, 9, 1)
AFTER = date(2024, 9, 10)


def scene(day, orbit=55):
    when = datetime(day.year, day.month, day.day, 11, tzinfo=UTC)
    return Scene(f"t_{day:%Y%m%d}_{orbit}", "t", when, "s1a", orbit, (f"i{day:%Y%m%d}_{orbit}",))


def ago(days, start=BEFORE):
    return start - timedelta(days=days)


class Catalogue:
    """Whatever the date range, it returns every pass: the filter must be ours."""

    def __init__(self, monkeypatch, scenes, image=lambda s: 0.1):
        self.scenes, self.image, self.searches, self.read = scenes, image, [], []
        monkeypatch.setattr(sentinel, "find_scenes", lambda *a: list(self.scenes))
        monkeypatch.setattr(sentinel, "_hrefs", self.hrefs)
        monkeypatch.setattr(sentinel, "read_scene", self.read_scene)
        aux_layers.reference_passes.cache_clear()

    def hrefs(self, ids):
        self.searches.append(ids)
        return [{"vv": i, "vh": i} for i in ids]

    def read_scene(self, s, area, hrefs=None):
        assert hrefs is None or [h["vv"] for h in hrefs] == list(s.items)
        self.read.append(s.id)
        return np.full((2, 3, 3), self.image(s), "float32")


def days(passes):
    return [(BEFORE - s.acquired.date()).days for s in passes]


def test_no_pass_after_before_closer_than_12_days_older_than_365_or_of_another_orbit(monkeypatch):
    kept = [scene(ago(d)) for d in (365, 100, 12)]
    others = [scene(ago(d)) for d in (366, 11, 0, -5)] + [scene(ago(50), orbit=18)]
    Catalogue(monkeypatch, sorted(kept + others, key=lambda s: s.acquired))
    assert days(aux_layers.reference_passes(AREA, 55, BEFORE, 365)) == [365, 100, 12]


@pytest.mark.parametrize("n", [5, 59])
def test_passes_are_spread_with_the_newest_and_the_oldest_and_searched_once(monkeypatch, n):
    every = [scene(ago(12 + 5 * k)) for k in reversed(range(n))]
    fake = Catalogue(monkeypatch, every)
    aux_layers.reference_stats(AREA, 55, BEFORE)
    used = aux_layers.reference_passes(AREA, 55, BEFORE, 365)
    assert len(used) == min(n, aux_layers.N_PASSES)
    assert used[0] == every[0] and used[-1] == every[-1]
    assert len(fake.searches) == 1 and len(fake.searches[0]) == len(used)
    assert sorted(fake.read) == [s.id for s in used]


def test_three_passes_give_none_and_four_give_median_and_sd_in_db(monkeypatch):
    four = [scene(ago(d)) for d in (80, 60, 40, 20)]
    Catalogue(monkeypatch, four[1:])
    assert aux_layers.reference_stats(AREA, 55, BEFORE) is None
    levels = dict(zip([s.id for s in four], (-20, -18, -12, -10), strict=True))
    Catalogue(monkeypatch, four, lambda s: 10 ** (levels[s.id] / 10))
    out = aux_layers.reference_stats(AREA, 55, BEFORE)
    assert out is not None and out.shape == (4, 3, 3)
    assert out[:2] == pytest.approx(-15, abs=1e-4)
    assert out[2:] == pytest.approx(np.std([-20, -18, -12, -10]), abs=1e-4)


def test_a_pixel_seen_three_times_is_missing_and_constant_passes_hit_the_sd_floor(monkeypatch):
    four = [scene(ago(d)) for d in (80, 60, 40, 20)]
    Catalogue(monkeypatch, four)

    def read(s, area, hrefs=None):
        out = np.full((2, 3, 3), 0.1, "float32")
        if s == four[0]:
            out[:, 0, 0] = np.nan
        return out

    monkeypatch.setattr(sentinel, "read_scene", read)
    out = aux_layers.reference_stats(AREA, 55, BEFORE)
    assert out is not None and np.isnan(out[:, 0, 0]).all() and np.isfinite(out[:, 1, 1]).all()
    codes = aux_layers.load_aux(["stats"], AREA, scene(AFTER))["stats"]
    assert codes.dtype == np.uint8 and codes[:, 0, 0].tolist() == [0, 0, 0, 0]
    assert codes[:2, 1, 1].tolist() == quantize(np.array([0.1, 0.1])).tolist()
    assert codes[2:, 1, 1].tolist() == [1, 1]  # 1 = 0.5 dB


def test_published_statistics_are_the_codes_of_the_training(monkeypatch, tmp_path):
    fake = Catalogue(monkeypatch, [scene(ago(d)) for d in (80, 60, 40, 20)])
    monkeypatch.setattr(context, "AUX", tmp_path)
    trained = aux_layers.load_aux(["stats"], AREA, scene(AFTER))["stats"]
    path = aux_layers.save_stats(AREA, 55, BEFORE)
    assert path.name == "aux-t-stats-55-2024-09.npz"
    config = tmp_path / "prebuilt.toml"
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    config.write_text(f'[t.stats-55-2024-09]\nurl = "file:///no"\nsha256 = "{sha}"\n')
    monkeypatch.setattr(context, "CONFIG", config)
    fake.read.clear()
    np.testing.assert_array_equal(aux_layers.load_stats(AREA, 55, BEFORE), trained)
    assert not fake.read
    for orbit, before in ((18, BEFORE), (55, date(2024, 10, 1))):
        with pytest.raises(context.MissingAux, match="no entry"):
            aux_layers.load_stats(AREA, orbit, before)
    monkeypatch.setattr(aux_layers, "STATS_RULE", "other")
    with pytest.raises(context.MissingAux, match="other rules"):
        aux_layers.load_stats(AREA, 55, BEFORE)


def test_load_aux_never_returns_zeros_for_a_missing_layer(monkeypatch):
    Catalogue(monkeypatch, [scene(ago(20))])
    with pytest.raises(context.MissingAux, match="aux_missing"):
        aux_layers.load_aux(["stats"], AREA, scene(AFTER))
    with pytest.raises(ValueError, match="unknown"):
        aux_layers.load_aux(["cover"], AREA, scene(AFTER))


def test_encode_errs_by_at_most_one_step_and_keeps_0_for_missing():
    lo, hi = aux_layers.SD_RANGE
    x = np.linspace(lo, hi, 1000)
    codes = aux_layers.encode(x, lo, hi)
    assert codes.dtype == np.uint8 and codes.min() == 1 and codes.max() == 255
    step = (hi - lo) / 254
    assert np.abs(lo + (codes - 1.0) * step - x).max() <= step
    assert aux_layers.encode(np.array([np.nan, lo - 9, hi + 9]), lo, hi).tolist() == [0, 1, 255]
    # the medians are coded as the tiles are
    db = np.linspace(-40, 10, 500)
    np.testing.assert_array_equal(aux_layers.encode(db, *DB_RANGE), quantize(10 ** (db / 10)))


def test_single_passes_are_the_latest_near_and_far_one_without_the_skipped_day(monkeypatch):
    # gaps counted from the "after" pass, 9 days after BEFORE
    gaps = [(200, 1), (61, 2), (60, 3), (30, 4), (25, 5)]
    passes = [scene(ago(g, AFTER)) for g, _ in gaps]
    levels = {s.id: -g / 10 for s, (g, _) in zip(passes, gaps, strict=True)}
    Catalogue(monkeypatch, passes, lambda s: 10 ** (levels[s.id] / 10))
    out = aux_layers.single_passes(AREA, scene(AFTER), skip=ago(25, AFTER))
    db = 10 * np.log10(dequantize(out[:, 0, 0]))
    assert db == pytest.approx([-3, -3, -6.1, -6.1], abs=0.1)
    out = aux_layers.single_passes(AREA, scene(AFTER), skip=None)
    assert 10 * np.log10(dequantize(out[0, 0, 0])) == pytest.approx(-2.5, abs=0.1)


def test_no_single_pass_gives_zeros(monkeypatch):
    Catalogue(monkeypatch, [])
    out = aux_layers.single_passes(AREA, scene(AFTER), skip=None)
    assert out.shape == (4, *sentinel.grid(AREA)[1]) and out.dtype == np.uint8 and not out.any()


def test_month_start_is_the_first_day_of_the_month_of_the_pass():
    assert aux_layers.month_start(scene(AFTER)) == BEFORE


DEM_ID = "Copernicus_DSM_COG_10_N16_00_E106_00_DEM"
HAND_URL = "https://glo-30-hand.s3.amazonaws.com/v1/2021/" + DEM_ID[:-4] + "_HAND.tif"


class Sources:
    """WorldCover, DEM and HAND rasters by href; `items` is what the catalogue has."""

    def __init__(
        self,
        monkeypatch,
        cover: float | np.ndarray = 40.0,
        dem: np.ndarray | None = None,
        hand: float | np.ndarray = 0.0,
    ):
        h, w = sentinel.grid(AREA)[1]
        ramp = np.tile(np.arange(w) * 10 * np.tan(np.radians(12.3)), (h, 1))
        self.arrays = {
            "wc": np.broadcast_to(cover, (h, w)),
            "dem": np.broadcast_to(ramp if dem is None else dem, (h, w)),
            HAND_URL: np.broadcast_to(hand, (h, w)),
        }
        self.items = {
            "esa-worldcover": [{"id": "ESA_2021", "assets": {"map": {"href": "wc"}}}],
            "cop-dem-glo-30": [{"id": DEM_ID, "assets": {"data": {"href": "dem"}}}],
        }
        monkeypatch.setattr(sentinel, "_search", lambda collection, **_: self.items[collection])
        monkeypatch.setattr(context, "_sign", lambda collection, hrefs: hrefs)
        monkeypatch.setattr(sentinel, "_read", lambda href, *a: self.arrays[href].astype("float32"))

    def static(self):
        return aux_layers.load_aux(["static"], AREA, None)["static"]


def test_static_is_cover_slope_and_hand_codes_with_0_for_missing(monkeypatch):
    h, w = sentinel.grid(AREA)[1]
    cover = np.full((h, w), 80.0)
    cover[0] = np.nan
    hand = np.full((h, w), 15.0)
    hand[0], hand[1], hand[2] = np.nan, 0, 99
    out = Sources(monkeypatch, cover=cover, hand=hand).static()
    assert out.shape == (3, h, w) and out.dtype == np.uint8
    assert (out[0, 0] == 0).all() and (out[0, 1:] == 80).all()
    # slope is not rounded up for the model: 12.3 degrees, not 13
    assert out[1, 3, 3] == aux_layers.encode(np.array(12.3), 0, 30)
    assert [out[2, r, 0] for r in range(4)] == [0, 1, 255, 128]  # HAND 0 m is not "missing"


def test_a_height_that_is_missing_gives_no_slope(monkeypatch):
    h, w = sentinel.grid(AREA)[1]
    dem = np.zeros((h, w))
    dem[5, 5] = np.nan
    out = Sources(monkeypatch, dem=dem).static()
    assert out[1, 5, 5] == 0 and out[1, 5, 6] == 0 and out[1, 0, 0] == 1


def test_every_worldcover_code_is_in_one_group_and_missing_in_none():
    codes = [c for group in COVER.values() for c in group]
    assert sorted(codes) == [10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100]
    assert list(COVER) == ["cropland", "trees", "urban", "wetland_water", "other"]


@pytest.mark.parametrize("collection", ["esa-worldcover", "cop-dem-glo-30"])
def test_no_item_is_missing(monkeypatch, collection):
    sources = Sources(monkeypatch)
    sources.items[collection] = []
    with pytest.raises(context.MissingAux, match=f"aux_missing: no {collection}"):
        sources.static()


def test_a_network_error_is_not_missing(monkeypatch):
    sources = Sources(monkeypatch)

    def fail(*a):
        raise sentinel.ReadFailed("read_failed: timeout")

    monkeypatch.setattr(sentinel, "_read", fail)
    with pytest.raises(sentinel.ReadFailed):
        sources.static()


def box(east):
    """A footprint from west of AREA to `east`."""
    ring = [(105.9, 15.9), (east, 15.9), (east, 16.1), (105.9, 16.1), (105.9, 15.9)]
    return {"type": "Polygon", "coordinates": [ring]}


def s2(day, tile="48QYD", cloud=10.0, baseline="05.00", name="", east=106.1):
    name = name or f"{tile}_{day:%Y%m%d}"
    properties = {
        "datetime": f"{day}T03:00:00Z",
        "s2:mgrs_tile": tile,
        "eo:cloud_cover": cloud,
        "s2:processing_baseline": baseline,
    }
    assets = {b: {"href": f"{name}/{b}"} for b in ("B03", "B08", "B11", "SCL")}
    assets["product-metadata"] = {"href": f"{name}/xml"}
    return {"id": name, "properties": properties, "assets": assets, "geometry": box(east)}


class Optical:
    """S2 items and their rasters: `dn` and `scl` by item id, a number or an (H, W) array."""

    def __init__(self, monkeypatch, items, dn=None, scl=None):
        self.items, self.dn, self.scl = items, dn or {}, scl or {}
        self.searches, self.signed, self.read = [], [], []
        monkeypatch.setattr(sentinel, "_search", self.search)
        monkeypatch.setattr(context, "_sign", self.sign)
        monkeypatch.setattr(sentinel, "_read", self.read_band)
        aux_layers.optical_scenes.cache_clear()

    def search(self, collection, **query):
        assert collection == "sentinel-2-l2a"
        self.searches.append(query)
        return list(self.items)  # whatever the date range: the filter must be ours

    def sign(self, collection, hrefs):
        self.signed.append(hrefs)
        return hrefs

    def read_band(self, href, epsg, transform, shape, resampling, src_nodata):
        name, band = href.split("/")
        self.read.append((name, band))
        assert src_nodata == 0 and (resampling == Resampling.nearest) == (band == "SCL")
        value = self.scl.get(name, 4) if band == "SCL" else self.dn.get(name, 2000)
        return np.broadcast_to(value, shape).astype("float32").copy()


def composite():
    return aux_layers.load_aux(["optical"], AREA, scene(AFTER))["optical"]


def reflectance(codes):
    return [(int(c) - 1) * hi / 254 for c, hi in zip(codes, (0.3, 0.6, 0.5), strict=True)]


def test_optical_takes_no_scene_after_the_month_start_minus_12_or_older_than_a_year(monkeypatch):
    kept = [s2(ago(d)) for d in (365, 100, 12)]
    others = [s2(ago(d)) for d in (366, 11, 0, -5)]
    Optical(monkeypatch, kept + others)
    used = aux_layers.optical_scenes(AREA, BEFORE)
    assert sorted(f["id"] for f in used) == sorted(f["id"] for f in kept)


def test_optical_takes_the_4_least_cloudy_of_each_mgrs_tile_in_one_search(monkeypatch):
    a = [s2(ago(20 + d), "48QYD", cloud=d) for d in range(6)]
    b = [s2(ago(20 + d), "48QZD", cloud=90 - d) for d in range(5)]
    again = s2(ago(20), "48QYD", cloud=0, baseline="02.00", name="older_processing")
    fake = Optical(monkeypatch, [again, *a, *b])
    out = composite()
    used = [f["id"] for f in aux_layers.optical_scenes(AREA, BEFORE)]
    assert sorted(used) == sorted(f["id"] for f in a[:4] + b[1:])  # one per acquisition
    assert len(fake.searches) == 1 and len(fake.signed) == 1
    assert len(fake.read) == len(set(fake.read)) == 8 * 4
    assert out.shape == (3, *sentinel.grid(AREA)[1]) and out.dtype == np.uint8


def test_both_processing_baselines_give_the_same_reflectance(monkeypatch):
    old = s2(ago(30), baseline="02.14")
    Optical(monkeypatch, [old], dn={old["id"]: 1500})
    before = composite()
    new = s2(ago(30), baseline="04.00")
    Optical(monkeypatch, [new], dn={new["id"]: 2500})
    np.testing.assert_array_equal(before, composite())
    assert reflectance(before[:, 0, 0]) == pytest.approx([0.15] * 3, abs=0.002)


def test_a_cloudy_pixel_is_left_out_and_a_pixel_never_clear_is_0(monkeypatch):
    items = [s2(ago(d), baseline="02.14") for d in (30, 40, 50)]
    h, w = sentinel.grid(AREA)[1]
    scl = {}
    for item, bad in zip(items, (8, 3, 11), strict=True):
        scl[item["id"]] = np.full((h, w), 4.0)
        scl[item["id"]][2, 2] = bad
    scl[items[0]["id"]][0, 0] = 9  # the brightest look is cloud here
    scl[items[0]["id"]][1] = np.nan  # outside its footprint
    dn = {items[0]["id"]: 3000, items[1]["id"]: 1000, items[2]["id"]: 1200}
    Optical(monkeypatch, items, dn=dn, scl=scl)
    out = composite()
    assert reflectance(out[:, 3, 3]) == pytest.approx([0.12] * 3, abs=0.002)
    assert reflectance(out[:, 0, 0]) == pytest.approx([0.11] * 3, abs=0.002)
    assert reflectance(out[:, 1, 1]) == pytest.approx([0.11] * 3, abs=0.002)
    assert out[:, 2, 2].tolist() == [0, 0, 0]


def test_no_optical_scene_is_missing_but_a_refused_search_is_not(monkeypatch):
    Optical(monkeypatch, [])
    with pytest.raises(context.MissingAux, match="aux_missing"):
        composite()

    def refused(**query):
        raise sentinel.ReadFailed("read_failed: Request rate limited or blocked")

    Optical(monkeypatch, [])
    monkeypatch.setattr(sentinel, "_search", refused)
    with pytest.raises(sentinel.ReadFailed):
        composite()


def test_scenes_that_cover_the_area_go_before_clearer_slivers(monkeypatch):
    slivers = [s2(ago(20 + d), cloud=0, east=106.002, name=f"sliver{d}") for d in range(4)]
    wider = s2(ago(40), cloud=80, east=106.006, name="wider")
    full = [s2(ago(50 + d), cloud=60 + d, name=f"full{d}") for d in range(3)]
    Optical(monkeypatch, [*slivers, wider, *full])
    used = [f["id"] for f in aux_layers.optical_scenes(AREA, BEFORE)]
    assert used == ["full0", "full1", "full2", "wider"]


XML = """<n1:Level-2A_User_Product><PROCESSING_BASELINE>04.00</PROCESSING_BASELINE>
<BOA_ADD_OFFSET_VALUES_LIST>
<BOA_ADD_OFFSET band_id="2">-1000</BOA_ADD_OFFSET>
<BOA_ADD_OFFSET band_id="7">-1000</BOA_ADD_OFFSET>
<BOA_ADD_OFFSET band_id="11">-1000</BOA_ADD_OFFSET>
</BOA_ADD_OFFSET_VALUES_LIST></n1:Level-2A_User_Product>"""
OLD = date(2021, 12, 1)  # the month of a pass before the baseline 04.00 era


def metadata(monkeypatch, answer):
    asked: list[str] = []

    def urlopen(url, timeout):
        asked.append(url)
        if isinstance(answer, Exception):
            raise answer
        return io.BytesIO(answer.encode())

    monkeypatch.setattr(aux_layers.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(sentinel.time, "sleep", lambda s: None)
    return asked


@pytest.mark.parametrize(("xml", "dn"), [(XML, 2500), ("<PROCESSING_BASELINE/>", 1500)])
def test_an_old_item_of_baseline_04_has_the_offset_its_metadata_says(monkeypatch, xml, dn):
    item = s2(ago(30, OLD), baseline="04.00")
    fake = Optical(monkeypatch, [item], dn={item["id"]: dn})
    asked = metadata(monkeypatch, xml)
    out = aux_layers._optical(AREA, OLD)
    assert reflectance(out[:, 0, 0]) == pytest.approx([0.15] * 3, abs=0.002)
    assert asked == [f"{item['id']}/xml"] and asked[0] in fake.signed[0]


def test_newer_items_and_old_baselines_need_no_metadata(monkeypatch):
    for before, baseline in ((BEFORE, "05.00"), (OLD, "02.14")):
        Optical(monkeypatch, [s2(ago(30, before), baseline=baseline)])
        asked = metadata(monkeypatch, AssertionError("asked"))
        aux_layers._optical(AREA, before)
        assert not asked


def test_metadata_that_cannot_be_read_is_not_an_offset_of_0(monkeypatch):
    Optical(monkeypatch, [s2(ago(30, OLD), baseline="04.00")])
    metadata(monkeypatch, OSError("timeout"))
    with pytest.raises(sentinel.ReadFailed):
        aux_layers._optical(AREA, OLD)
