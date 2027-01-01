import json
from datetime import UTC, date, datetime
from types import SimpleNamespace

import data_aux
import numpy as np
import pytest

import data
from floodlens import aux_layers, context, sentinel
from floodlens.preprocess import DB_RANGE
from floodlens.types import Area, Scene

H = 8
# every pixel of the area grid differs, so a window cut from the wrong place shows
MEDIAN = np.arange(2 * H * H).reshape(H, 2 * H) / 8 - 30  # dB
CODES = (np.arange(2 * H * H) % 250 + 1).astype("uint8").reshape(H, 2 * H)
TRAIN, VAL = data.split_tiles("train", 4), data.split_tiles("val", 2)
STATS_EXTRA = data_aux.PARTS["stats_extra"]  # `fake` replaces PARTS
AREA = Area("dry", "dry", "dry", (106.0, 16.0, 106.01, 16.01), 32648)


def scene(area):
    when = datetime(2024, 9, 10, 11, tzinfo=UTC)
    return Scene(f"{area}_20240910T1100_55", area, when, "s1a", 55, ("i",))


class Fake:
    """Statistics of a tile: `none` has too few passes, `half` covers half of it."""

    def __init__(self, monkeypatch, tmp_path):
        self.none, self.half, self.fail, self.calls, self.skipped = set(), set(), {}, [], {}
        dry = SimpleNamespace(area=AREA, scene=scene("dry"), names=("d-0", "d-1"))
        dry.windows = ((0, 0), (0, H))
        monkeypatch.setattr(data_aux, "find", lambda job: None)  # not the runs on this PC
        monkeypatch.setattr(data, "SIZE", H)
        monkeypatch.setattr(data, "_dry_passes", lambda: {"p": dry})
        monkeypatch.setattr(data, "download", lambda tiles, layers: None)
        monkeypatch.setattr(data, "_catalog", lambda: {t: {"pre": [t]} for t in TRAIN + VAL})
        monkeypatch.setattr(data, "_day", lambda product: date(2024, 8, 5))
        monkeypatch.setattr(data, "_place", self.place)
        monkeypatch.setattr(data, "_same_pass", lambda area, image: (scene(area.id), []))
        monkeypatch.setattr(data, "DEV_LOG", tmp_path / "dev_uses.csv")
        monkeypatch.setattr(data, "WAITS", ())
        monkeypatch.setattr(aux_layers, "reference_stats", self.stats)
        monkeypatch.setattr(aux_layers, "reference_passes", lambda *a: (scene(a[0].id),))
        monkeypatch.setattr(aux_layers, "single_passes", self.singles)
        parts = {
            "stats_train": (("stats", "passes"), {"train": (0, 4)}),
            "stats_val": (("stats", "passes"), {"val": (0, 2), "dry_train": (0, None)}),
            "timing": (("stats", "passes"), {"train": (0, 4)}),
            "static_train": (("static",), {"train": (0, 4)}),
            "static_val": (("static",), {"val": (0, 2), "dry_train": (0, None)}),
            "optical_train": (("optical",), {"train": (0, 4)}),
            "optical_val": (("optical",), {"val": (0, 2), "dry_train": (0, None)}),
        }
        monkeypatch.setattr(aux_layers, "_optical", self.optical)
        monkeypatch.setattr(aux_layers, "optical_scenes", self.optical_scenes)
        monkeypatch.setattr(aux_layers, "_static", self.static)
        monkeypatch.setattr(data_aux, "PARTS", parts)
        self.tiles = tmp_path / "data"
        self.tiles.mkdir()
        for split, names in (("train", TRAIN[:3]), ("val", VAL), ("dry_train", ["d-0", "d-1"])):
            tile = np.full((5, H, H), 100, "uint8")
            data.write_split(split, {n: tile for n in names}, self.tiles)
        (self.tiles / "vn_dev.npz").write_bytes(b"not a zip: opening it fails")

    def place(self, tile):
        return None, Area(tile, tile, tile, AREA.bbox, AREA.epsg), (..., slice(H), slice(H))

    def stats(self, area, orbit, before, *a, **kw):
        self.calls.append(area.id)
        if self.fail.get(area.id):
            raise self.fail[area.id].pop()
        if area.id in self.none:
            return None
        out = np.tile(MEDIAN, (4, 1, 1)).astype("float32")
        if area.id in self.half:
            out[:, : H // 2] = np.nan
        return out

    def static(self, area):
        self.calls.append(area.id)
        if self.fail.get(area.id):
            raise self.fail[area.id].pop()
        if area.id in self.none:
            raise context.MissingAux(f"aux_missing: no item over {area.id}")
        out = np.stack([CODES, CODES, CODES])
        out[:, : H // 2] = 0  # open sea: no land cover, still a tile
        return out

    def optical_scenes(self, area, before):
        return ({"id": f"s2-{area.id}"},)

    def optical(self, area, before):
        assert before == date(2024, 9, 1)
        out = self.static(area)  # half the area empty, or MissingAux
        return out if area.id in self.half else np.stack([CODES, CODES, CODES])

    def singles(self, area, scene, skip):
        self.skipped[area.id] = skip
        return np.tile(CODES, (4, 1, 1))


@pytest.fixture
def fake(monkeypatch, tmp_path):
    return Fake(monkeypatch, tmp_path)


def progress(work):
    return json.loads((work / "progress.json").read_text("utf-8"))


def test_one_file_per_layer_of_the_tiles_data_has(fake, tmp_path):
    work = tmp_path / "out"
    report = data_aux.main("stats_train", work, fake.tiles)
    stats = data.load_split("train", work / "stats")
    assert list(stats) == sorted(TRAIN[:3])  # TRAIN[3] is not in data: not tried
    assert TRAIN[3] not in fake.calls
    assert stats[TRAIN[0]].shape == (4, H, H)
    passes = data.load_split("train", work / "passes")
    assert (passes[TRAIN[0]] == CODES[:, :H]).all() and fake.skipped[TRAIN[0]] == date(2024, 8, 5)
    entry = report["splits"]["train"]
    assert (entry["wanted"], entry["built"], entry["missing"]) == (3, 3, {})
    assert report["tiles"][TRAIN[0]] == {
        "before": "2024-09-01",
        "after": scene(TRAIN[0]).id,
        "passes": [scene(TRAIN[0]).id],
    }
    assert progress(work)["finished"] and progress(work)["job"] == "aux_stats_train"
    assert not data.DEV_LOG.exists()
    assert json.loads((work / "aux_report.json").read_text("utf-8")) == report


def test_missing_is_reported_and_never_written(fake, tmp_path):
    fake.none, fake.half = {TRAIN[0]}, {TRAIN[1]}
    work = tmp_path / "out"
    entry = data_aux.main("stats_train", work, fake.tiles)["splits"]["train"]
    assert set(entry["missing"]) == set(TRAIN[:2])
    assert entry["missing_share"] == pytest.approx(2 / 3, abs=1e-3)
    for layer in ("stats", "passes"):
        assert list(data.load_split("train", work / layer)) == [TRAIN[2]]
    assert progress(work)["finished"]


def test_val_gets_no_single_passes_and_dry_windows_are_cut_like_data(fake, tmp_path):
    work = tmp_path / "out"
    report = data_aux.main("stats_val", work, fake.tiles)
    assert list(data.load_split("val", work / "stats")) == sorted(VAL)
    assert list(data.load_split("dry_train", work / "stats")) == ["d-0", "d-1"]
    assert list(data.load_split("dry_train", work / "passes")) == ["d-0", "d-1"]
    assert not (work / "passes/val.npz").exists()
    assert report["splits"]["dry_train"]["built"] == 2 and fake.skipped["dry"] is None
    stats = data.load_split("dry_train", work / "stats")
    passes = data.load_split("dry_train", work / "passes")
    for name, cols in (("d-0", slice(0, H)), ("d-1", slice(H, 2 * H))):  # dry.windows
        np.testing.assert_array_equal(stats[name][0], aux_layers.encode(MEDIAN[:, cols], *DB_RANGE))
        np.testing.assert_array_equal(passes[name][0], CODES[:, cols])


def test_a_dry_pass_without_statistics_loses_all_its_windows(fake, tmp_path):
    fake.none = {"dry"}
    entry = data_aux.main("stats_val", tmp_path / "out", fake.tiles)["splits"]["dry_train"]
    assert set(entry["missing"]) == {"d-0", "d-1"} and entry["built"] == 0


def test_a_network_error_is_left_and_the_second_session_goes_on(fake, tmp_path):
    fake.fail = {TRAIN[1]: [sentinel.ReadFailed("read_failed: timeout")]}
    first, second = tmp_path / "s1", tmp_path / "s2"
    fake.none = {TRAIN[0]}
    data_aux.main("stats_train", first, fake.tiles)
    p = progress(first)
    assert not p["finished"] and list(p["left"]) == [TRAIN[1]] and "error" not in p
    fake.calls.clear()
    report = data_aux.main("stats_train", second, fake.tiles, previous=first)
    assert fake.calls == [TRAIN[1]]  # neither the built nor the missing tile again
    assert progress(second)["finished"] and progress(second)["session"] == 2
    assert list(report["splits"]["train"]["missing"]) == [TRAIN[0]]
    assert list(data.load_split("train", second / "stats")) == sorted(TRAIN[1:3])
    assert set(report["tiles"]) >= set(TRAIN[1:3])


def test_an_unexpected_error_is_not_missing(fake, tmp_path):
    fake.fail = {TRAIN[1]: [ValueError("boom")]}
    work = tmp_path / "out"
    entry = data_aux.main("stats_train", work, fake.tiles)["splits"]["train"]
    assert not entry["missing"] and not progress(work)["finished"]
    assert "boom" in progress(work)["error"]


def test_missing_aux_becomes_a_bad_tile(fake, monkeypatch):
    def none(*a):
        raise context.MissingAux("aux_missing: x")

    monkeypatch.setattr(aux_layers, "load_aux", none)
    with pytest.raises(data.BadTile, match="aux_missing"):
        data_aux.read_tile(("stats",), TRAIN[0])


def test_timing_measures_the_three_levels(fake, tmp_path, monkeypatch):
    monkeypatch.setattr(data_aux, "STEP", 1)
    monkeypatch.setattr(data_aux, "GROUP", 1)
    fake.none = {TRAIN[1]}
    work = tmp_path / "out"
    report = data_aux.main("timing", work, fake.tiles)["timing"]
    assert [g["workers"] for g in report] == [4, 8, 16]
    assert sorted(fake.calls) == sorted(TRAIN[:3])
    assert set(report[0]["hours"]) == {"851", "620", "1704"}
    assert report[1]["errors"] and report[0]["mb_per_tile"]["stats"] > 0
    assert report[0]["s_per_tile"] >= 0 and "cpu_share" in report[0]
    assert progress(work)["finished"]


def test_stored_readers_refuse_vn_dev(fake):
    with pytest.raises(PermissionError):
        data.stored_names("vn_dev", fake.tiles)
    with pytest.raises(PermissionError):
        data.stored_valid("vn_dev", fake.tiles, [])
    assert data.stored_names("train", fake.tiles / "nowhere") == set()
    assert not data.DEV_LOG.exists()


def test_a_window_data_dropped_does_not_make_a_resumed_pass_be_read_again(fake, tmp_path):
    (fake.tiles / "dry_train.npz").unlink()
    data.write_split("dry_train", {"d-0": np.full((5, H, H), 100, "uint8")}, fake.tiles)
    fake.fail = {VAL[0]: [sentinel.ReadFailed("read_failed: timeout")]}
    first, second = tmp_path / "s1", tmp_path / "s2"
    data_aux.main("stats_val", first, fake.tiles)
    fake.calls.clear()
    data_aux.main("stats_val", second, fake.tiles, previous=first)
    assert fake.calls == [VAL[0]] and progress(second)["finished"]
    assert list(data.load_split("dry_train", second / "stats")) == ["d-0"]


def test_the_report_names_the_passes_of_each_dry_pass(fake, tmp_path):
    report = data_aux.main("stats_val", tmp_path / "out", fake.tiles)
    assert report["tiles"]["p"]["passes"] == [scene("dry").id]


@pytest.mark.parametrize(
    "reason", ["post_not_in_catalog", "post_mixes_passes", "label: missing", "grid_mismatch"]
)
def test_only_a_missing_layer_counts_as_missing(fake, tmp_path, monkeypatch, reason):
    def same_pass(area, image):
        if area.id == TRAIN[1]:
            raise data.BadTile(reason)
        return scene(area.id), []

    monkeypatch.setattr(data, "_same_pass", same_pass)
    first, second = tmp_path / "s1", tmp_path / "s2"
    entry = data_aux.main("stats_train", first, fake.tiles)["splits"]["train"]
    assert entry["missing"] == {} and entry["built"] == 2
    assert not progress(first)["finished"] and reason in progress(first)["error"]
    monkeypatch.setattr(data, "_same_pass", lambda area, image: (scene(area.id), []))
    fake.calls.clear()
    entry = data_aux.main("stats_train", second, fake.tiles, previous=first)["splits"]["train"]
    assert fake.calls == [TRAIN[1]] and entry["built"] == 3 and progress(second)["finished"]


def test_a_tile_with_too_few_passes_keeps_its_dates_for_audit(fake, tmp_path):
    fake.none = {TRAIN[0]}
    report = data_aux.main("stats_train", tmp_path / "out", fake.tiles)
    assert report["tiles"][TRAIN[0]]["after"] == scene(TRAIN[0]).id
    assert report["tiles"][TRAIN[0]]["passes"] == [scene(TRAIN[0]).id]


def test_static_needs_no_pass_and_no_coverage(fake, tmp_path, monkeypatch):
    def never(*a, **kw):
        raise AssertionError("no pass for a static layer")

    monkeypatch.setattr(data, "_same_pass", never)
    monkeypatch.setattr(aux_layers, "reference_passes", never)
    work = tmp_path / "train"
    fake.none = {TRAIN[0]}
    report = data_aux.main("static_train", work, fake.tiles)
    static = data.load_split("train", work / "static")
    assert list(static) == sorted(TRAIN[1:3]) and static[TRAIN[1]].shape == (3, H, H)
    assert list(report["splits"]["train"]["missing"]) == [TRAIN[0]]
    assert list(report["mb_per_tile"]) == ["static"] and progress(work)["finished"]
    work = tmp_path / "val"
    fake.none = set()
    data_aux.main("static_val", work, fake.tiles)
    assert list(data.load_split("val", work / "static")) == sorted(VAL)
    static = data.load_split("dry_train", work / "static")
    np.testing.assert_array_equal(static["d-1"][0][H // 2 :], CODES[H // 2 : H, H:])


def test_a_static_network_error_is_left_not_missing(fake, tmp_path):
    fake.fail = {TRAIN[1]: [sentinel.ReadFailed("read_failed: timeout")]}
    work = tmp_path / "out"
    entry = data_aux.main("static_train", work, fake.tiles)["splits"]["train"]
    assert entry["missing"] == {} and list(progress(work)["left"]) == [TRAIN[1]]


def test_optical_is_built_for_the_month_of_the_pass_and_its_scenes_recorded(fake, tmp_path):
    work = tmp_path / "train"
    fake.none, fake.half = {TRAIN[0]}, {TRAIN[1]}
    report = data_aux.main("optical_train", work, fake.tiles)
    assert list(data.load_split("train", work / "optical")) == [TRAIN[2]]
    entry = report["splits"]["train"]
    assert set(entry["missing"]) == set(TRAIN[:2])  # no scene, or clear on half the image
    assert report["tiles"][TRAIN[0]] == {
        "before": "2024-09-01",
        "after": scene(TRAIN[0]).id,
        "scenes": [f"s2-{TRAIN[0]}"],
    }
    assert list(report["mb_per_tile"]) == ["optical"] and progress(work)["finished"]
    fake.none, fake.half = set(), set()
    work = tmp_path / "val"
    data_aux.main("optical_val", work, fake.tiles)
    assert list(data.load_split("val", work / "optical")) == sorted(VAL)
    stored = data.load_split("dry_train", work / "optical")
    np.testing.assert_array_equal(stored["d-1"][0], CODES[:H, H:])


def test_a_refused_optical_read_is_left_not_missing(fake, tmp_path):
    fake.fail = {TRAIN[1]: [sentinel.ReadFailed("read_failed: Request rate limited or blocked")]}
    work = tmp_path / "out"
    entry = data_aux.main("optical_train", work, fake.tiles)["splits"]["train"]
    assert entry["missing"] == {} and list(progress(work)["left"]) == [TRAIN[1]]


@pytest.mark.parametrize("layer", ["stats", "static"])
def test_the_rest_part_of_a_layer_takes_the_train_tiles_after_the_screens(layer):
    layers, splits = data_aux.PARTS[f"{layer}_train"]
    first, stop = splits["train"]
    assert (first, stop) == (0, 1000)
    assert data_aux.PARTS[f"{layer}_train_rest"] == (layers, {"train": (stop, None)})


def test_the_statistics_of_the_extra_tiles_are_built_on_the_extra_build(
    fake, tmp_path, monkeypatch
):
    names = data.split_tiles("train_extra", 2)
    tile = np.full((5, H, H), 100, "uint8")
    data.write_split("train_extra", dict.fromkeys(names, tile), fake.tiles)
    monkeypatch.setattr(data_aux, "PARTS", {"stats_extra": STATS_EXTRA})
    monkeypatch.setattr(data, "_catalog", lambda: {t: {"pre": [t]} for t in names})
    asked = []
    monkeypatch.setattr(data_aux, "need", lambda job: asked.append(job) or fake.tiles)
    work = tmp_path / "out"
    fake.none = {names[0]}
    entry = data_aux.main("stats_extra", work)["splits"]["train_extra"]
    assert asked == ["data_extra"] and (entry["wanted"], entry["built"]) == (2, 1)
    for layer in ("stats", "passes"):
        assert list(data.load_split("train_extra", work / layer)) == [names[1]]
    assert progress(work)["finished"] and progress(work)["job"] == "aux_stats_extra"
