import csv
import hashlib
import inspect
import io
import json
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

import data
from floodlens import context, dry, sentinel
from floodlens.baselines import load_thresholds
from floodlens.types import Scene

ROWS = {
    split: [r for r in csv.DictReader(Path("data/splits.csv").open()) if r["split"] == split]
    for split in ("train", "val", "vn_dev", "vn_test", "vn_agree", "dropped")
}
SHAPE = (1024, 1024)
CATALOG = {}  # tile -> {"pre": [GRD products], "post": [...]}, filled by fake_geoid


@pytest.fixture(autouse=True)
def paths(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "DEV_LOG", tmp_path / "dev_uses.csv")
    monkeypatch.setattr(data, "GEOID", tmp_path / "geoid")
    monkeypatch.setattr(sentinel, "CACHE", tmp_path / "cache")
    CATALOG.clear()
    monkeypatch.setattr(data, "_catalog", lambda: CATALOG)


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
        data.pc_tile(test_tile)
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


# --- storage


def test_write_split_appends_and_refuses_a_tile_twice(tmp_path):
    a, b = data.split_tiles("val", 2)
    tile = codes(np.zeros((8, 8), "uint8"))
    data.write_split("val", {b: tile}, tmp_path)
    data.write_split("val", {a: tile + 1}, tmp_path)
    data.write_split("val", {}, tmp_path)
    got = data.load_split("val", tmp_path)
    assert list(got) == sorted([a, b])  # not the order of writing: retries change it
    np.testing.assert_array_equal(got[a], tile + 1)
    with pytest.raises(ValueError, match="twice"):
        data.write_split("val", {a: tile}, tmp_path)


def test_appending_works_past_the_4_gb_limit_of_plain_zip(tmp_path, monkeypatch):
    monkeypatch.setattr(zipfile, "ZIP64_LIMIT", 700)  # one tile fits, three do not
    tiles = data.split_tiles("val", 3)
    tile = codes(np.zeros((8, 8), "uint8"))
    for name in tiles:
        data.write_split("val", {name: tile}, tmp_path)
    got = data.load_split("val", tmp_path)
    assert list(got) == sorted(tiles)
    np.testing.assert_array_equal(got[tiles[0]], tile)


def test_output_over_the_disk_limit_stops_with_a_clear_error(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "MAX_OUTPUT", 100)
    name = data.split_tiles("val")[0]
    with pytest.raises(RuntimeError, match="limit"):
        data.write_split("val", {name: codes(np.zeros((8, 8), "uint8"))}, tmp_path)


def stored(tmp_path):
    """A data output with two tiles in each split a training reads, and one vn_dev tile."""
    out = tmp_path / "data"
    out.mkdir()
    dry_names = next(iter(data._dry_passes().values())).names[:2]
    wanted = {s: data.split_tiles(s, 2)[::-1] for s in ("train", "val")} | {"dry_train": dry_names}
    for split, names in wanted.items():
        tiles = {n: codes(np.full((8, 8), k, "uint8")) for k, n in enumerate(names)}
        data.write_split(split, tiles, out)
    data.write_split("vn_dev", {data.split_tiles("vn_dev")[0]: codes(np.zeros((8, 8)))}, out)
    return out


def test_unpacked_splits_are_memory_mapped_and_equal_the_stored_ones(tmp_path):
    out, tiles = stored(tmp_path), tmp_path / "tiles"
    data.unpack(out, tiles)
    data.unpack(out, tiles)  # once is enough
    for split in ("train", "val", "dry_train"):
        want, got = data.load_split(split, out), data.load_split(split, tiles)
        assert list(got) == list(want) == sorted(want)
        for name in want:
            np.testing.assert_array_equal(got[name], want[name])
            assert isinstance(got[name].base, np.memmap)
    assert not list(tiles.glob("vn_dev*")) and not data.DEV_LOG.exists()


def test_unpack_reads_many_tiles_in_parallel_into_name_order(tmp_path):
    out, tiles = tmp_path / "data", tmp_path / "tiles"
    out.mkdir()
    names = data.split_tiles("val", 13)[::-1]
    data.write_split("val", {n: codes(np.full((8, 8), k)) for k, n in enumerate(names)}, out)
    for split in ("train", "dry_train"):
        data.write_split(split, {}, out)
    data.unpack(out, tiles)
    assert json.loads((tiles / "val.json").read_text("utf-8")) == sorted(names)
    with np.load(out / "val.npz") as z:
        for name, got in data.load_split("val", tiles).items():
            np.testing.assert_array_equal(got, z[name])


def test_the_unpacked_path_keeps_the_locks_and_the_log(tmp_path):
    out, tiles = stored(tmp_path), tmp_path / "tiles"
    data.unpack(out, tiles)
    locked = ROWS["vn_test"][0]["tile"]
    (tiles / "val.json").write_text(json.dumps([locked, locked + "x"]), "utf-8")
    with pytest.raises(PermissionError):
        data.load_split("val", tiles)
    np.save(tiles / "vn_dev.npy", np.zeros((1, 5, 8, 8), "uint8"))
    (tiles / "vn_dev.json").write_text(json.dumps(data.split_tiles("vn_dev", 1)), "utf-8")
    with pytest.raises(ValueError, match="purpose"):
        data.load_split("vn_dev", tiles)
    assert len(data.load_split("vn_dev", tiles, purpose="x")) == 1
    assert len(data.DEV_LOG.read_text().splitlines()) == 2
    np.savez(out / "train.npz", allow_pickle=False, **{locked: codes(np.zeros((8, 8)))})
    with pytest.raises(PermissionError):
        data.unpack(out, tmp_path / "other")
    assert not list((tmp_path / "other").glob("train*"))


def test_unpack_stops_before_filling_the_disk_and_leaves_no_partial_split(tmp_path, monkeypatch):
    out, tiles = stored(tmp_path), tmp_path / "tiles"
    usage = type("U", (), {"free": 10})
    monkeypatch.setattr(data.shutil, "disk_usage", lambda path: usage)
    with pytest.raises(RuntimeError, match="free"):
        data.unpack(out, tiles)
    assert not list(tiles.glob("*.npy"))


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


BEFORE = "S1A_IW_GRDH_1SDV_20240805T105808_20240805T105833_055077_06B5DF_5DB0_COG"
PRODUCT = "S1A_IW_GRDH_1SDV_20240910T105808_20240910T105833_055602_06C990_60C3_COG"


def fake_geoid(
    tile, label, pre=0.05, post: float | np.ndarray = 0.005, validity=None, products=(PRODUCT,)
):
    CATALOG[tile] = {"pre": [BEFORE], "post": list(products)}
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
            SOURCE_PRODUCTS=json.dumps(["unused"]),
        )


ORBITS = {"20240805": "055077_06B5DF"}


def scene(tile, day):
    item = f"S1A_IW_GRDH_1SDV_{day}T105808_{day}T105833_{ORBITS.get(day, '055602_06C990')}_rtc"
    when = datetime.strptime(day, "%Y%m%d").replace(hour=10, minute=58, tzinfo=UTC)
    return Scene(f"{tile}_{day}", tile, when, "sentinel-1a", 55, (item,))


def fake_pc(monkeypatch, tile, days, level):
    """Planetary Computer with one pass per day; level(day) -> dB-free linear image on the grid."""
    scenes = {d: scene(tile, d) for d in days}

    def find_scenes(area, start, end):
        return [s for d, s in scenes.items() if f"{start:%Y%m%d}" <= d <= f"{end:%Y%m%d}"]

    def read_scene(s, area):
        shape = sentinel.grid(area)[1]
        return np.broadcast_to(np.asarray(level(s.id[-8:]), "float32"), (2, *shape)).copy()

    monkeypatch.setattr(sentinel, "find_scenes", find_scenes)
    monkeypatch.setattr(sentinel, "read_scene", read_scene)


# a train tile in the zone and near the place of EMSR754-4-4, so the fake grid fits it
@pytest.fixture
def train_tile(monkeypatch):
    rows, tile = data._rows(), data.split_tiles("train")[0]
    box = {k: rows["EMSR754-4-4"][k] for k in ("minx", "miny", "maxx", "maxy")}
    monkeypatch.setattr(data, "_rows", lambda: rows | {tile: rows[tile] | box})
    return tile


def test_train_tiles_use_planetary_computer_pixels_of_geoids_own_two_passes(
    monkeypatch, train_tile
):
    label = np.full(SHAPE, 2, "uint8")
    validity = np.ones(SHAPE, "uint8")
    validity[0, 2] = 0
    # GEOID's own pixels are missing everywhere: they must play no part
    fake_geoid(train_tile, label, pre=np.nan, post=np.nan, validity=validity)
    image = np.full((1052, 1052), 0.005)
    image[:, 1000:] = np.nan  # no Planetary Computer data there

    def pick(*_):
        raise AssertionError("training pairs are GEOID's dates, not pick_reference")

    monkeypatch.setattr(sentinel, "pick_reference", pick)
    days = ("20240805", "20240817", "20240910")
    fake_pc(monkeypatch, train_tile, days, lambda d: 0.05 if d == "20240805" else image)
    out = data.pc_tile(train_tile)
    assert out.shape == (5, *SHAPE) and out.dtype == np.uint8
    pair = data.dequantize(out[:4])
    assert pair[:, 5, 5] == pytest.approx([0.05, 0.05, 0.005, 0.005], rel=0.03)
    assert out[4, 0, :4].tolist() == [2, 2, 255, 2]
    assert (out[4, :, 1000:] == 255).all() and (out[2:4, :, 1000:] == 0).all()


@pytest.mark.parametrize(
    "days, products, reason",
    [
        (("20240910",), None, "pre_not_in_catalog"),
        (("20240805",), None, "post_not_in_catalog"),
        (("20240805", "20240910"), "mixed", "post_mixes_passes"),
    ],
)
def test_a_tile_planetary_computer_cannot_give_is_dropped_with_a_reason(
    monkeypatch, train_tile, days, products, reason
):
    fake_geoid(train_tile, np.full(SHAPE, 2, "uint8"))
    if products:
        CATALOG[train_tile]["post"] = [PRODUCT, OTHER_ORBIT]
    fake_pc(monkeypatch, train_tile, days, lambda d: 0.05)
    good, broken = data.read_all([train_tile], data.pc_tile)
    assert not good and reason in broken[train_tile]


def test_a_pass_over_midnight_is_searched_on_both_days(monkeypatch, train_tile):
    fake_geoid(train_tile, np.full(SHAPE, 2, "uint8"))
    late = "S1A_IW_GRDH_1SDV_20240909T235950_20240910T000015_055602_06C990_1111_COG"
    CATALOG[train_tile]["post"] = [PRODUCT, late]
    asked = []

    def find_scenes(area, start, end):
        asked.append((f"{start:%Y%m%d}", f"{end:%Y%m%d}"))
        return [scene(train_tile, "20240805"), scene(train_tile, "20240910")]

    fake_pc(monkeypatch, train_tile, (), lambda d: 0.05)
    monkeypatch.setattr(sentinel, "find_scenes", find_scenes)
    data.pc_tile(train_tile)
    assert ("20240909", "20240910") in asked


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


# --- dry_train


def test_dry_train_is_every_window_of_the_eight_locked_passes():
    passes = data._dry_passes()
    assert len(passes) == 8 and {p.area.id for p in passes.values()} == set(dry.TRAIN)
    assert sum(len(p.names) for p in passes.values()) == 8 * 16
    assert len({n for p in passes.values() for n in p.names}) == 8 * 16


def test_a_window_touching_vn_test_cannot_be_written_or_loaded(monkeypatch, tmp_path):
    allowed = [p for p in data._dry_passes().values() if p.area.id == "le-thuy"][0]
    name = allowed.names[0]
    tile = codes(np.zeros((8, 8), "uint8"))
    data.write_split("dry_train", {name: tile}, tmp_path)
    assert list(data.load_split("dry_train", tmp_path)) == [name]
    # as if a vn_test tile lay on that area
    monkeypatch.setattr(dry, "vn_test_bounds", lambda path: [allowed.area.bbox])
    assert not [n for p in data._dry_passes().values() if p.area.id == "le-thuy" for n in p.names]
    with pytest.raises(PermissionError):
        data.write_split("dry_train", {name: tile}, tmp_path)
    with pytest.raises(PermissionError):
        data.load_split("dry_train", tmp_path)


def test_dry_train_takes_no_other_tile(tmp_path):
    for split in ("train", "vn_dev", "vn_test"):
        with pytest.raises(PermissionError):
            data.write_split(
                "dry_train", {ROWS[split][0]["tile"]: codes(np.zeros((8, 8)))}, tmp_path
            )


@pytest.fixture
def dry_world(monkeypatch):
    """A le-thuy pass whose layers are made up: returns its id and what the fakes answer."""
    pass_id, p = next((k, p) for k, p in data._dry_passes().items() if p.area.id == "le-thuy")
    shape = sentinel.grid(p.area)[1]
    before = scene("le-thuy", "20250101")
    image = np.full((2, *shape), 0.005, "float32")
    image[:, :, :3] = np.nan
    gfm = np.zeros(shape, "uint8")
    gfm[0, 5] = 1
    permanent = np.zeros(shape, bool)
    permanent[0, 6] = True
    world = {"gfm": (gfm, np.ones(shape, bool)), "reference": before}

    def read_scene(s, area):
        return np.full((2, *shape), 0.05, "float32") if s is before else image

    def fetch(s, area):
        if isinstance(world["gfm"], Exception):
            raise world["gfm"]
        return world["gfm"]

    monkeypatch.setattr(sentinel, "find_scenes", lambda *a: [before, p.scene])
    monkeypatch.setattr(sentinel, "pick_reference", lambda *a: world["reference"])
    monkeypatch.setattr(sentinel, "read_scene", read_scene)
    monkeypatch.setattr(data.fetch_gfm, "fetch", fetch)
    monkeypatch.setattr(context, "permanent_water", lambda area: permanent)
    return pass_id, world


def test_dry_tiles_pair_the_locked_pass_with_its_reference_and_ignore_gfm_flood(dry_world):
    pass_id, _ = dry_world
    out = data.dry_pass(pass_id)
    assert out.shape == (16, 5, *SHAPE) and out.dtype == np.uint8
    first = out[0]  # window (0, 0)
    assert data.dequantize(first[:4])[:, 9, 9] == pytest.approx(
        [0.05, 0.05, 0.005, 0.005], rel=0.03
    )
    assert first[4, 0, :8].tolist() == [255, 255, 255, 0, 0, 255, 1, 0]
    assert data.DRY_PAIRS[pass_id] == scene("le-thuy", "20250101").id


def test_a_missing_or_partial_gfm_layer_is_a_read_to_repeat_not_dry_land(dry_world):
    pass_id, world = dry_world
    flood, footprint = world["gfm"]
    half = footprint.copy()
    half[: len(half) // 2] = False
    for answer in (data.fetch_gfm.NoGfmItem("read_failed: no GFM item"), (flood, half)):
        world["gfm"] = answer
        good, broken = data.read_all([pass_id], data.dry_pass)
        # read_split only repeats reasons that start like this, anything else is dropped
        assert not good and broken[pass_id].startswith("ReadFailed")


def test_a_dry_pass_without_reference_is_dropped_with_a_reason(dry_world):
    pass_id, world = dry_world
    world["reference"] = None
    good, broken = data.read_all([pass_id], data.dry_pass)
    assert not good and "no_reference" in broken[pass_id]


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


@pytest.fixture
def offline(monkeypatch):
    """main() without a network: readers return ready tiles; `fail` maps tile -> errors to raise."""
    label = np.zeros((64, 64), "uint8")
    label[:32] = 2
    five, fail, calls, waits = codes(label), {}, [], []

    def reader(array):
        def read(tile):
            order.append("read")
            calls.append(tile)
            if fail.get(tile):
                raise fail[tile].pop()
            return array

        return read

    asked, order = [], []
    monkeypatch.setattr(data, "_catalog", lambda: order.append("catalog") or CATALOG)
    passes = data._dry_passes()

    def dry_pass(pass_id):
        out = np.stack([five] * len(passes[pass_id].names))
        if pass_id == next(iter(passes)):
            out[0, 4] = 255
        return reader(out)(pass_id)

    monkeypatch.setattr(data, "dry_pass", dry_pass)
    monkeypatch.setattr(data, "download", lambda tiles, layers=(): asked.append((tiles, layers)))
    monkeypatch.setattr(data, "pc_tile", reader(five))
    monkeypatch.setattr(data, "dev_tile", reader(np.concatenate([five, five])))
    monkeypatch.setattr(data.time, "sleep", waits.append)
    monkeypatch.setattr(data, "CHUNK", 2)  # several appends per split
    return type(
        "Offline",
        (),
        {"fail": fail, "calls": calls, "waits": waits, "asked": asked, "order": order},
    )


SIZES: Any = {"n_train": 3, "n_val": 1, "n_dev": 2}


def test_main_builds_everything_offline(tmp_path, offline):
    train, dev = data.split_tiles("train", 3), data.split_tiles("vn_dev", 2)
    offline.fail[train[1]] = [data.BadTile("post_not_in_catalog")]
    report = data.main(tmp_path / "out", **SIZES)
    assert report == json.loads((tmp_path / "out/data_report.json").read_text())
    assert report["splits"]["train"]["tiles"] == 2 and report["splits"]["vn_dev"]["tiles"] == 2
    assert report["splits"]["train"]["dropped"] == {"post_not_in_catalog": 1}
    assert list(report["splits"]["train"]["broken"]) == [train[1]]
    assert load_thresholds(tmp_path / "out/baseline.toml")[0] <= -15
    assert json.loads((tmp_path / "out/progress.json").read_text())["finished"]
    assert list(data.load_split("train", tmp_path / "out")) == sorted([train[0], train[2]])
    half = 64 * 32
    assert report["splits"]["train"]["label_pixels"]["flood"] == 2 * half
    assert report["splits"]["train"]["label_share"] == {
        "background": 0.5, "permanent": 0.0, "flood": 0.5, "nodata": 0.0
    }  # fmt: skip
    assert report["vn_dev_with_gfm"] == 2
    assert len(data.DEV_LOG.read_text().splitlines()) == 2  # header and the build itself
    # train and val need no GEOID image, only labels
    assert offline.asked[0] == ([*train, *data.split_tiles("val", 1)], ("label", "validity"))
    assert offline.asked[1] == (dev, ())  # the default: every layer
    assert offline.order[0] == "catalog"  # filled before the threads that share it
    entry = report["splits"]["dry_train"]
    assert (entry["passes"], entry["wanted"], entry["tiles"]) == (8, 128, 127)
    assert entry["dropped"] == {"no labelled pixel with both images": 1}
    assert entry["label_pixels"]["flood"] == 127 * 64 * 32
    assert len(data.load_split("dry_train", tmp_path / "out")) == 127


def test_a_dry_pass_that_keeps_failing_leaves_the_build_unfinished(tmp_path, offline):
    first = next(iter(data._dry_passes()))
    offline.fail[first] = [timeout() for _ in range(20)]
    report = data.main(tmp_path / "s1", **SIZES)
    p = json.loads((tmp_path / "s1/progress.json").read_text())
    assert not p["finished"] and list(p["left"]) == [first]
    assert report["splits"]["dry_train"]["broken"] == {}
    splits = {s: report["splits"][s] for s in ("train", "val", "vn_dev")}
    offline.fail.clear()
    offline.calls.clear()
    report = data.main(tmp_path / "s2", previous=tmp_path / "s1", **SIZES)
    assert offline.calls == list(data._dry_passes())  # no tile of a split is read again
    assert {s: report["splits"][s] for s in splits} == splits and report["vn_dev_with_gfm"] == 2
    assert len(data.load_split("val", tmp_path / "s2")) == 1
    assert report["splits"]["dry_train"]["tiles"] == 127
    assert json.loads((tmp_path / "s2/progress.json").read_text())["finished"]


def test_the_default_build_asks_for_every_tile():
    defaults = inspect.signature(data.main).parameters
    assert defaults["n_train"].default is None and defaults["n_val"].default is None


def test_a_second_local_run_into_the_same_folder_goes_on_or_starts_over(tmp_path, offline):
    first, out = data.split_tiles("train", 1)[0], tmp_path / "out"
    offline.fail[first] = [timeout() for _ in range(5)]
    data.main(out, **SIZES)
    report = data.main(out, previous=out, **SIZES)  # unfinished: appends
    assert report["splits"]["train"]["tiles"] == 3 == len(data.load_split("train", out))
    report = data.main(out, previous=out, **SIZES)  # finished: from scratch, no tile twice
    assert report["splits"]["train"]["tiles"] == 3 == len(data.load_split("train", out))


def timeout():
    return sentinel.ReadFailed("read_failed: timeout")


def test_network_errors_are_read_again_after_a_wait(tmp_path, offline):
    tile = data.split_tiles("train", 3)[1]
    offline.fail[tile] = [timeout(), timeout()]
    report = data.main(tmp_path / "out", **SIZES)
    assert report["splits"]["train"]["broken"] == {} and report["splits"]["train"]["tiles"] == 3
    assert offline.waits == list(data.WAITS[:2])
    assert (
        offline.calls.count(tile) == 3 and offline.calls.count(data.split_tiles("val", 1)[0]) == 1
    )


def test_a_lasting_network_failure_never_drops_a_tile_and_the_next_session_goes_on(
    tmp_path, offline
):
    names = data.split_tiles("train", 3)
    offline.fail[names[0]] = [data.BadTile("pre_not_in_catalog")]
    offline.fail[names[1]] = [timeout() for _ in range(20)]
    report = data.main(tmp_path / "s1", **SIZES)
    p = json.loads((tmp_path / "s1/progress.json").read_text())
    assert not p["finished"] and names[1] in p["left"]
    assert names[1] not in report["splits"]["train"]["broken"]
    assert (tmp_path / "s1/baseline.toml").exists()  # val is complete, the sweep does not wait

    offline.fail.clear()
    offline.calls.clear()
    report = data.main(tmp_path / "s2", previous=tmp_path / "s1", **SIZES)
    assert names[0] not in offline.calls and names[2] not in offline.calls
    assert offline.calls.count(names[1]) == 1
    assert report["splits"]["train"]["broken"] == {names[0]: "BadTile: pre_not_in_catalog"}
    p = json.loads((tmp_path / "s2/progress.json").read_text())
    assert p["finished"] and p["session"] == 2
    assert list(data.load_split("train", tmp_path / "s2")) == sorted(names[1:])
    assert report["splits"]["train"]["label_pixels"]["flood"] == 2 * 64 * 32


@pytest.mark.parametrize("split", ["train", "val"])
def test_one_unreadable_tile_does_not_hold_back_the_other_splits(tmp_path, offline, split):
    tile = data.split_tiles(split, 1)[0]
    offline.fail[tile] = [timeout() for _ in range(5)]
    report = data.main(tmp_path / "s1", **SIZES)
    p = json.loads((tmp_path / "s1/progress.json").read_text())
    assert not p["finished"] and list(p["left"]) == [tile] and "error" not in p
    built = {s: e["tiles"] for s, e in report["splits"].items()}
    want = {"train": 3, "val": 1, "vn_dev": 2, "dry_train": 127}
    assert built == want | {split: want[split] - 1}
    assert report["splits"]["vn_dev"]["label_pixels"]["flood"] == 2 * 64 * 32
    assert (tmp_path / "s1/baseline.toml").exists() == (split != "val")


def test_a_tile_unreadable_in_two_sessions_stops_the_run_and_is_kept(tmp_path, offline):
    tile = data.split_tiles("train", 1)[0]
    offline.fail[tile] = [timeout() for _ in range(10)]
    data.main(tmp_path / "s1", **SIZES)
    report = data.main(tmp_path / "s2", previous=tmp_path / "s1", **SIZES)
    p = json.loads((tmp_path / "s2/progress.json").read_text())
    assert not p["finished"] and p["error"].startswith("unreadable in two sessions: ")
    assert tile in p["error"] and report["splits"]["train"]["broken"] == {}
    assert report["splits"]["dry_train"]["tiles"] == 127
    data.main(tmp_path / "s3", previous=tmp_path / "s2", **SIZES)  # with the cause fixed
    p = json.loads((tmp_path / "s3/progress.json").read_text())
    assert p["finished"] and "error" not in p


def test_a_tile_not_reached_in_time_has_not_failed_yet(tmp_path, offline, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(data, "session_age", lambda: data.LAST_READ + 1)
        data.main(tmp_path / "s1", **SIZES)
    offline.fail[data.split_tiles("train", 1)[0]] = [timeout() for _ in range(5)]
    data.main(tmp_path / "s2", previous=tmp_path / "s1", **SIZES)
    assert "error" not in json.loads((tmp_path / "s2/progress.json").read_text())


def test_reading_stops_before_the_session_limit(tmp_path, offline, monkeypatch):
    monkeypatch.setattr(data, "session_age", lambda: data.LAST_READ + 1)
    data.main(tmp_path / "out", **SIZES)
    p = json.loads((tmp_path / "out/progress.json").read_text())
    assert not p["finished"] and not offline.calls and not offline.waits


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


def test_an_incomplete_download_never_looks_finished(tmp_path, monkeypatch):
    def download(*_, **__):
        raise RuntimeError("download incomplete")

    monkeypatch.setattr(data, "download", download)
    with pytest.raises(RuntimeError):
        data.main(tmp_path / "out", **SIZES)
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


def test_unpack_joins_the_parts_of_a_layer(tmp_path):
    one, two, tiles = tmp_path / "one", tmp_path / "two", tmp_path / "tiles"
    one.mkdir()
    two.mkdir()
    a, b, c = data.split_tiles("train", 3)
    val = data.split_tiles("val")[0]
    data.write_split(
        "train", {c: np.full((5, 8, 8), 3, "uint8"), a: np.full((5, 8, 8), 1, "uint8")}, one
    )
    data.write_split("train", {b: np.full((5, 8, 8), 2, "uint8")}, two)
    data.write_split("val", {val: np.full((5, 8, 8), 4, "uint8")}, two)
    data.write_split("dry_train", {}, two)  # no dry_train anywhere else
    data.unpack([one, two], tiles)
    got = data.load_split("train", tiles)
    assert list(got) == sorted([a, b, c])
    assert [int(got[n][0, 0, 0]) for n in (a, b, c)] == [1, 2, 3]
    assert int(data.load_split("val", tiles)[val][0, 0, 0]) == 4
    assert not list(tiles.glob("dry_train*"))
    data.write_split("train", {a: codes(np.zeros((8, 8)))}, two)
    with pytest.raises(ValueError, match="two"):
        data.unpack([one, two], tmp_path / "again")


# --- the extra training tiles of E1


def test_train_extra_is_a_split_of_its_own_and_never_val_or_vietnam():
    extra = data.split_tiles("train_extra")
    assert len(extra) == 3000 and data.split_tiles("train_extra", 2) == extra[:2]
    assert data.split_tiles("train_extra", 0) == []
    for split in ROWS:
        assert not set(extra) & {r["tile"] for r in ROWS[split]}
    assert not {t.split("-")[0] for t in extra} & {r["event_id"] for r in ROWS["val"]}
    assert len(data.split_tiles("train")) == 3000  # as before


def test_the_extra_build_reads_only_its_own_tiles(tmp_path, offline):
    extra = data.split_tiles("train_extra", 3)
    offline.fail[extra[0]] = [data.BadTile("post_not_in_catalog")]
    report = data.main(tmp_path / "out", n_train=3, extra=True)
    assert list(report["splits"]) == ["train_extra"]
    assert report["splits"]["train_extra"]["tiles"] == 2
    assert offline.calls == extra and [a for a, _ in offline.asked] == [extra]
    assert list(data.load_split("train_extra", tmp_path / "out")) == sorted(extra[1:])
    p = json.loads((tmp_path / "out/progress.json").read_text())
    assert p["finished"] and p["job"] == "data_extra"
    assert sorted(f.name for f in (tmp_path / "out").iterdir()) == [
        "data_report.json", "progress.json", "train_extra.npz"
    ]  # fmt: skip
    assert not data.DEV_LOG.exists()  # vn_dev stays closed


def test_an_unfinished_extra_build_goes_on(tmp_path, offline):
    extra = data.split_tiles("train_extra", 2)
    offline.fail[extra[0]] = [timeout() for _ in range(20)]
    data.main(tmp_path / "s1", n_train=2, extra=True)
    offline.fail.clear()
    offline.calls.clear()
    data.main(tmp_path / "s2", n_train=2, previous=tmp_path / "s1", extra=True)
    assert offline.calls == [extra[0]]
    assert len(data.load_split("train_extra", tmp_path / "s2")) == 2


def test_the_extra_tiles_are_unpacked_beside_the_others(tmp_path):
    out, more, tiles = stored(tmp_path), tmp_path / "more", tmp_path / "tiles"
    more.mkdir()
    name = data.split_tiles("train_extra", 1)[0]
    data.write_split("train_extra", {name: codes(np.zeros((8, 8), "uint8"))}, more)
    data.unpack(out, tiles)
    assert not (tiles / "train_extra.npy").exists()
    data.unpack([more], tiles)
    assert list(data.load_split("train_extra", tiles)) == [name]
    assert len(data.load_split("train", tiles)) == 2
