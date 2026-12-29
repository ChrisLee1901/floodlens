import csv
import hashlib
import io
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

import data
from floodlens import sentinel
from floodlens.baselines import load_thresholds
from floodlens.types import Scene

ROWS = {
    split: [r for r in csv.DictReader(Path("data/splits.csv").open()) if r["split"] == split]
    for split in ("train", "val", "vn_dev", "vn_test", "vn_agree", "dropped")
}
SHAPE = (1024, 1024)


@pytest.fixture(autouse=True)
def paths(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "DEV_LOG", tmp_path / "dev_uses.csv")
    monkeypatch.setattr(data, "GEOID", tmp_path / "geoid")
    monkeypatch.setattr(sentinel, "CACHE", tmp_path / "cache")


def codes(label, *vh):
    """(5, H, W) stored tile: constant bands and a label map."""
    vh_pre, vh_post = vh or (-12, -22)
    out = np.empty((5, *label.shape), "uint8")
    for i, db in enumerate((-6, vh_pre, -14, vh_post)):
        out[i] = data.quantize(np.array(10 ** (db / 10)))
    out[4] = label
    return out


# --- vn_test stays locked


@pytest.mark.parametrize("split", ["vn_test", "vn_agree", "dropped", "../vn_test"])
def test_locked_splits_cannot_be_selected_or_loaded(split, tmp_path):
    with pytest.raises(PermissionError):
        data.split_tiles(split)
    with pytest.raises(PermissionError):
        data.load_split(split, tmp_path, purpose="x")
    with pytest.raises(PermissionError):
        data.write_split(split, {}, tmp_path)


def test_vn_test_tiles_cannot_be_downloaded_read_or_smuggled_into_an_allowed_file(tmp_path):
    test_tile = ROWS["vn_test"][0]["tile"]
    with pytest.raises(PermissionError):
        data.download([ROWS["train"][0]["tile"], test_tile])
    with pytest.raises(PermissionError):
        data.read_geoid(test_tile)
    with pytest.raises(PermissionError):
        data.dev_tile(test_tile)
    tile = codes(np.zeros((8, 8), "uint8"))
    for split in ("train", "val", "vn_dev"):
        with pytest.raises(PermissionError):
            data.write_split(split, {test_tile: tile}, tmp_path)
        # a file made by other means
        np.savez(tmp_path / f"{split}.npz", allow_pickle=False, **{test_tile: tile})
        with pytest.raises(PermissionError):
            data.load_split(split, tmp_path, purpose="x")


def test_selection_is_the_lowest_ranks_and_never_vietnam():
    vietnam = {"EMSR848", "EMSR754", "EMSR399", "EMSR450", "EMSR844"}
    for split, n in (("train", 500), ("val", 100)):
        tiles = data.split_tiles(split, n)
        by_rank = sorted(ROWS[split], key=lambda r: int(r["rank"]))
        assert tiles == [r["tile"] for r in by_rank[:n]]
        assert not {t.split("-")[0] for t in tiles} & vietnam
    assert len(data.split_tiles("vn_dev")) == 51


# --- vn_dev is logged


def test_every_vn_dev_open_is_logged_and_needs_a_purpose(tmp_path):
    name = data.split_tiles("vn_dev")[0]
    data.write_split("vn_dev", {name: codes(np.zeros((8, 8), "uint8"))}, tmp_path)
    with pytest.raises(ValueError, match="purpose"):
        data.load_split("vn_dev", tmp_path)
    assert not data.DEV_LOG.exists()
    for purpose in ("first", "second, with a comma"):
        assert list(data.load_split("vn_dev", tmp_path, purpose=purpose)) == [name]
    rows = list(csv.DictReader(data.DEV_LOG.open()))
    assert [r["purpose"] for r in rows] == ["first", "second, with a comma"]
    assert set(rows[0]) == {"opened_at", "commit", "purpose"}


def test_other_splits_are_not_logged(tmp_path):
    name = data.split_tiles("val")[0]
    tile = codes(np.zeros((8, 8), "uint8"))
    data.write_split("val", {name: tile}, tmp_path)
    np.testing.assert_array_equal(data.load_split("val", tmp_path)[name], tile)
    assert not data.DEV_LOG.exists()


# --- reading tiles


def write_tif(path, array, nodata=None, **tags):
    path.parent.mkdir(parents=True, exist_ok=True)
    profile = {"driver": "GTiff", "dtype": array.dtype, "count": array.shape[0], "nodata": nodata}
    profile |= {"height": array.shape[1], "width": array.shape[2], "crs": "EPSG:32648"}
    # EMSR754-4-4's real origin, with the rounding noise GEOID files have
    transform = from_origin(716800.0000000001, 2324480.0000000005, 10, 10)
    with rasterio.open(path, "w", transform=transform, **profile) as f:
        f.write(array)
        f.update_tags(**tags)


PRODUCT = "S1A_IW_GRDH_1SDV_20240910T105808_20240910T105833_055602_06C990_60C3_COG"


def fake_geoid(
    tile, label, pre=0.05, post: float | np.ndarray = 0.005, validity=None, products=(PRODUCT,)
):
    folder = data.GEOID / "geoid-flood" / tile.rsplit("-", 1)[0]
    write_tif(folder / f"label/{tile}_label.tif", label[None], 255)
    valid = np.ones(SHAPE, "uint8") if validity is None else validity
    write_tif(folder / f"validity/{tile}_validity.tif", valid[None], 0)
    for name, level in (("pre_20240805T105808", pre), ("post_20240910T105808", post)):
        image = np.broadcast_to(np.asarray(level, "float32"), (2, *SHAPE)).copy()
        write_tif(
            folder / f"s1rtc/{tile}_s1rtc_{name}.tif",
            image,
            np.nan,
            SOURCE_PRODUCTS=json.dumps(products),
        )


def test_read_geoid_ignores_pixels_without_validity_or_imagery():
    tile = data.split_tiles("train")[0]
    label = np.full(SHAPE, 2, "uint8")
    post = np.full(SHAPE, 0.005)
    post[0, 0], post[0, 1] = np.nan, 0
    validity = np.ones(SHAPE, "uint8")
    validity[0, 2] = 0
    fake_geoid(tile, label, post=post, validity=validity)
    out = data.read_geoid(tile)
    assert out.shape == (5, *SHAPE) and out.dtype == np.uint8
    assert out[4, 0, :4].tolist() == [255, 255, 255, 2]
    assert out[2:4, 0, 0].tolist() == [0, 0]


def test_broken_tiles_are_counted_with_a_reason():
    good, empty, missing = data.split_tiles("train", 3)
    fake_geoid(good, np.zeros(SHAPE, "uint8"))
    fake_geoid(empty, np.full(SHAPE, 255, "uint8"))
    tiles, broken = data.read_all([good, empty, missing], data.read_geoid, workers=2)
    assert list(tiles) == [good]
    assert set(broken) == {empty, missing}
    assert "no labelled pixel" in broken[empty] and "missing" in broken[missing]


def scene(tile, day):
    item = f"S1A_IW_GRDH_1SDV_{day}T105808_{day}T105833_055602_06C990_rtc"
    when = datetime.strptime(day, "%Y%m%d").replace(hour=10, minute=58, tzinfo=UTC)
    return Scene(f"{tile}_{day}", tile, when, "sentinel-1a", 55, (item,))


def test_dev_tile_reads_production_pairs_on_the_label_grid(monkeypatch):
    tile = "EMSR754-4-4"
    label = np.zeros(SHAPE, "uint8")
    label[0, 0] = 2
    fake_geoid(tile, label)
    scenes = [scene(tile, d) for d in ("20240805", "20240817", "20240910")]
    asked = {}

    def find_scenes(area, start, end):
        asked.update(area=area, start=start, end=end)
        return scenes

    def read_scene(s, area):
        transform, shape = sentinel.grid(area)
        out = np.full((2, *shape), 0.05 if s is scenes[1] else 0.005, "float32")
        col, row = ~transform @ (716800, 2324480)
        out[:, round(row), round(col)] = 0.5  # marks the label grid's first pixel
        return out

    monkeypatch.setattr(sentinel, "find_scenes", find_scenes)
    monkeypatch.setattr(sentinel, "pick_reference", lambda s, c, area: scenes[1])
    monkeypatch.setattr(sentinel, "read_scene", read_scene)
    gfm = np.zeros((1052, 1052), "uint8")
    monkeypatch.setattr(data.fetch_gfm, "fetch", lambda s, a: (gfm, gfm == 0))
    out = data.dev_tile(tile)
    assert out.shape == (len(data.DEV_BANDS), *SHAPE)
    assert asked["area"].epsg == 32648 and (asked["end"] - asked["start"]).days == 60
    pair = data.dequantize(out[:4])
    assert pair[:, 0, 0] == pytest.approx([0.5] * 4, rel=0.03)  # aligned with the label
    assert pair[:, 5, 5] == pytest.approx([0.05, 0.05, 0.005, 0.005], rel=0.03)
    assert out[4, 0, 0] == 2 and (out[9] == 0).all()
    assert data.DEV_PAIRS[tile] == (scenes[2].id, scenes[1].id)

    monkeypatch.setattr(sentinel, "pick_reference", lambda s, c, area: None)
    with pytest.raises(data.BadTile, match="no_reference"):
        data.dev_tile(tile)


def test_only_a_missing_gfm_item_may_be_skipped(monkeypatch):
    tile = "EMSR754-4-4"
    fake_geoid(tile, np.zeros(SHAPE, "uint8"))
    scenes = [scene(tile, "20240817"), scene(tile, "20240910")]
    monkeypatch.setattr(sentinel, "find_scenes", lambda *a: scenes)
    monkeypatch.setattr(sentinel, "pick_reference", lambda *a: scenes[0])
    monkeypatch.setattr(sentinel, "read_scene", lambda *a: np.ones((2, 1052, 1052), "float32"))

    error = data.fetch_gfm.NoGfmItem("read_failed: no GFM item")

    def fail(*_):
        raise error

    monkeypatch.setattr(data.fetch_gfm, "fetch", fail)
    assert (data.dev_tile(tile)[9] == 255).all()  # not judged, never "dry"
    error = sentinel.ReadFailed("read_failed: timeout")
    with pytest.raises(sentinel.ReadFailed, match="timeout"):
        data.dev_tile(tile)


# --- change_rule sweep


def test_sweep_finds_the_best_pair_and_writes_a_loadable_config(tmp_path):
    # flood falls from -14.4 to -17.6 dB; dark fields stay at -18.6 before and after
    flood = codes(np.full((20, 20), 2, "uint8"), -14.4, -17.6)
    fields = codes(np.zeros((20, 20), "uint8"), -18.6, -18.6)
    table = data.sweep({"a": flood, "b": fields})
    assert len(table) == 9 * 6
    assert {(r["vh_max"], r["drop_min"]) for r in table} == {
        (v, d) for v in range(-23, -14) for d in range(1, 7)
    }
    best = data.best(table)
    assert (best["vh_max"], best["drop_min"]) == (-17, 3)  # ties go to the stricter rule
    assert best["flood_iou"] == 1
    path = tmp_path / "baseline.toml"
    path.write_text(data.baseline_toml(best, n_tiles=2), "utf-8")
    assert load_thresholds(path) == (-17, 3)


def test_main_builds_everything_offline(tmp_path, monkeypatch):
    label = np.zeros(SHAPE, "uint8")
    label[:512] = 2

    def download(tiles):
        for t in tiles[:-1]:
            fake_geoid(t, label)
        fake_geoid(tiles[-1], np.full(SHAPE, 255, "uint8"))  # arrives, but has no label

    def dev_tile(tile):
        five = data.read_geoid(tile)
        return np.concatenate([five, five])

    monkeypatch.setattr(data, "download", download)
    monkeypatch.setattr(data, "dev_tile", dev_tile)
    report = data.main(tmp_path / "out", n_train=2, n_val=1, n_dev=2)
    assert report == json.loads((tmp_path / "out/data_report.json").read_text())
    assert report["splits"]["train"]["tiles"] == 2 and report["splits"]["vn_dev"]["tiles"] == 1
    assert list(report["splits"]["vn_dev"]["broken"]) == [data.split_tiles("vn_dev", 2)[1]]
    assert load_thresholds(tmp_path / "out/baseline.toml")[0] <= -15
    assert json.loads((tmp_path / "out/progress.json").read_text())["finished"]
    assert len(data.load_split("train", tmp_path / "out")) == 2
    assert len(data.DEV_LOG.read_text().splitlines()) == 2  # header and the build itself


def test_a_malformed_tile_is_broken_not_a_crash():
    errors = {"a": KeyError("SOURCE_PRODUCTS"), "b": ValueError("bad date")}

    def read(tile):
        raise errors[tile]

    good, broken = data.read_all(["a", "b"], read)
    assert not good and "SOURCE_PRODUCTS" in broken["a"] and "bad date" in broken["b"]


@pytest.mark.parametrize("failures, ok", [(0, True), (4, True), (5, False)])
def test_download_waits_out_the_rate_limit_then_gives_up(monkeypatch, failures, ok):
    codes_left = iter([1] * failures + [0] * 5)
    calls, waits = [], []

    def run(cmd):
        calls.append(cmd)
        return type("R", (), {"returncode": next(codes_left)})

    source = b"script"
    monkeypatch.setattr(data.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(source))
    monkeypatch.setattr(data, "GET_DATA_SHA256", hashlib.sha256(source).hexdigest())
    monkeypatch.setattr(data.subprocess, "run", run)
    monkeypatch.setattr(data.time, "sleep", waits.append)
    tiles = data.split_tiles("val", 2)
    if ok:
        data.download(tiles)
    else:
        with pytest.raises(RuntimeError, match="download"):
            data.download(tiles)
    assert waits == [300] * min(failures, 4) and calls[0][-2:] == tiles


def small_main(tmp_path, monkeypatch, dev_tile, download=None):
    label = np.zeros(SHAPE, "uint8")
    label[:512] = 2
    offline = download or (lambda tiles: [fake_geoid(t, label) for t in tiles])
    monkeypatch.setattr(data, "download", offline)
    monkeypatch.setattr(data, "dev_tile", dev_tile)
    monkeypatch.setattr(data.time, "sleep", lambda s: None)
    return data.main(tmp_path / "out", n_train=1, n_val=1, n_dev=1)


def test_an_incomplete_download_never_looks_finished(tmp_path, monkeypatch):
    def download(tiles):
        raise RuntimeError("download incomplete")

    with pytest.raises(RuntimeError):
        small_main(tmp_path, monkeypatch, None, download)
    assert not (tmp_path / "out/progress.json").exists()


@pytest.mark.parametrize("failures, ok", [(1, True), (2, False)])
def test_a_network_error_is_retried_once_then_stops_the_run(tmp_path, monkeypatch, failures, ok):
    left = [sentinel.ReadFailed("read_failed: timeout")] * failures

    def dev_tile(tile):
        if left:
            raise left.pop()
        five = data.read_geoid(tile)
        return np.concatenate([five, five])

    if ok:
        report = small_main(tmp_path, monkeypatch, dev_tile)
        assert report["splits"]["vn_dev"]["tiles"] == 1
    else:
        with pytest.raises(RuntimeError, match="network"):
            small_main(tmp_path, monkeypatch, dev_tile)
        assert not (tmp_path / "out/progress.json").exists()


NEXT_SLICE = "S1A_IW_GRDH_1SDV_20240910T105833_20240910T105858_055602_06C990_AAAA_COG"
OTHER_ORBIT = "S1A_IW_GRDH_1SDV_20240912T225114_20240912T225139_055638_06CAF6_69CD_COG"


@pytest.mark.parametrize(
    "products, days, error",
    [
        ((PRODUCT, NEXT_SLICE), ("20240817", "20240910"), None),  # that slice is not on PC
        ((NEXT_SLICE, PRODUCT), ("20240817", "20240910"), None),
        ((PRODUCT, OTHER_ORBIT), ("20240817", "20240910"), "post_mixes_passes"),
        ((PRODUCT, NEXT_SLICE), ("20240817",), "post_not_in_catalog"),
    ],
)
def test_a_missing_slice_is_a_gap_but_two_passes_are_refused(monkeypatch, products, days, error):
    tile = "EMSR754-4-4"
    fake_geoid(tile, np.full(SHAPE, 2, "uint8"), products=products)
    scenes = [scene(tile, d) for d in days]
    image = np.full((2, 1052, 1052), 0.05, "float32")
    image[:, 500:] = np.nan  # where the missing slice would be
    gfm = np.zeros((1052, 1052), "uint8")
    monkeypatch.setattr(sentinel, "find_scenes", lambda *a: scenes)
    monkeypatch.setattr(sentinel, "pick_reference", lambda *a: scenes[0])
    monkeypatch.setattr(sentinel, "read_scene", lambda *a: image)
    monkeypatch.setattr(data.fetch_gfm, "fetch", lambda *a: (gfm, gfm == 0))
    if error:
        with pytest.raises(data.BadTile, match=error):
            data.dev_tile(tile)
        return
    out = data.dev_tile(tile)
    assert (out[:4, 600:] == 0).all() and (out[:4, :400] > 0).all()  # a gap, not dry land
