import json
from typing import Any

import diagnose
import numpy as np
import pytest
import torch
import train
from session import Session

import data
from floodlens import context, sentinel
from floodlens.metrics import confusion, flood_iou
from floodlens.types import Area


def stored(pred):
    """(2, H, W) uint8 probabilities that are sure of the class map `pred`."""
    return np.stack([pred == 1, pred == 2]).astype("uint8") * 255


def run_fixes(pred, label, cover: Any = 40, dark: Any = False, slope: Any = 0, occurrence: Any = 0):
    layers = (np.broadcast_to(a, label.shape) for a in (cover, dark, slope, occurrence))
    return diagnose.fixes(stored(pred), label, *layers)


def blocks(*values):
    """A one-row map as 10 x 10 blocks: sieve needs more pixels than a cluster."""
    return np.kron(np.array([values]), np.ones((10, 10))).astype("uint8")


def scene_of_errors():
    label = np.zeros((40, 40), "uint8")
    label[5:25, 5:25] = 2
    label[30:, :10] = 1
    label[:2] = 255
    pred = label.copy()
    pred[pred == 255] = 0
    pred[5:25, 15:25] = 0  # half the flood is missed
    pred[30:, :10] = 2  # permanent water called flood
    pred[30:36, 30:36] = 2  # 36 pixels of false flood: under 0.5 ha
    pred[10:20, 28:38] = 2  # 100 pixels of false flood
    return pred, label


def test_each_fix_removes_its_own_error_only():
    pred, label = scene_of_errors()
    out = run_fixes(pred, label, cover=40, dark=True, slope=9)
    false = {n: int(((p == 2) & (t != 2) & (t != 255)).sum()) for n, (p, t) in out.items()}
    missed = {n: int(((t == 2) & (p != 2)).sum()) for n, (p, t) in out.items()}
    assert false["base"] == 100 + 36 + 100 and missed["base"] == 200
    assert false["permanent"] == 136 and missed["permanent"] == 200
    assert false["cropland_fp"] == false["slope_fp"] == 0
    assert false["small"] == false["small_rule"] == 200
    assert missed["missed_dark"] == 0 and missed["missed_bright"] == 200
    assert false["missed_dark"] == false["base"]
    base = flood_iou(confusion(*out["base"])) or 0
    # not "edge": it also drops right pixels of the band; not the real rule: true flood too
    for name in ("permanent", "cropland_fp", "small", "missed_dark", "slope_fp"):
        assert (flood_iou(confusion(*out[name])) or 0) >= base, name


def test_permanent_water_from_the_labels_turns_other_water_into_flood():
    out = run_fixes(blocks(1, 2, 1), blocks(2, 1, 0))
    np.testing.assert_array_equal(out["permanent"][0], blocks(2, 1, 2))


def test_the_real_small_cluster_rule_also_drops_true_flood_and_counts_all_water():
    label = np.full((30, 30), 0, "uint8")
    label[2:6, 2:6] = 2
    label[10:20, 10:14] = 2
    pred = label.copy()
    pred[10:20, 14:16] = 1  # permanent water touching the second patch: one cluster of 60
    out = run_fixes(pred, label)
    assert out["small_rule"][0][2:6, 2:6].sum() == 0 and out["small"][0][2:6, 2:6].all()
    assert (out["small_rule"][0][10:20, 10:14] == 2).all()


def test_small_clusters_count_the_jrc_permanent_water_as_postprocess_does():
    label = np.zeros((30, 30), "uint8")
    pred = label.copy()
    pred[2:6, 2:6] = 2  # 16 pixels beside 60 of permanent water the model did not call water
    pred[20:24, 20:24] = 2  # 16 beside water that is not permanent enough, or unknown
    occurrence = label.copy()
    occurrence[2:6, 6:21] = 90
    occurrence[24:, 20:] = 50
    occurrence[18:20, 20:] = 255
    out = run_fixes(pred, label, occurrence=occurrence)
    for name in ("small", "small_rule"):
        assert (out[name][0][2:6, 2:6] == 2).all() and not out[name][0][20:24, 20:24].any()


def test_missing_land_cover_is_not_cropland():
    steep = np.where(blocks(1, 0) == 1, 255, 9)
    out = run_fixes(blocks(2, 2), blocks(0, 0), cover=blocks(0, 40), slope=steep)
    np.testing.assert_array_equal(out["cropland_fp"][0], blocks(2, 0))
    np.testing.assert_array_equal(out["slope_fp"][0], blocks(2, 0))  # unknown is not steep


def test_edge_is_the_band_on_both_sides_of_the_flood_border_only():
    label = np.zeros((12, 12), "uint8")
    label[:, 6:] = 2
    assert (diagnose.edge(label) == np.isin(np.arange(12), [4, 5, 6, 7])).all()
    label[:, :6] = 255  # no border: the other side is unlabelled
    assert not diagnose.edge(label).any()
    label[:, :6] = 1  # permanent water is labelled non-flood
    assert diagnose.edge(label)[0].sum() == 4


def test_best_threshold_matches_a_brute_force_loop():
    hist = np.random.default_rng(0).integers(0, 50, (2, 256))
    want = []
    for k in range(256):
        tp, fp = hist[1, k:].sum(), hist[0, k:].sum()
        want.append(tp / (hist[1].sum() + fp))
    threshold, iou = diagnose.best_threshold(hist)
    assert iou == pytest.approx(max(want)) and threshold == int(np.argmax(want)) / 255


def test_gains_are_over_the_counted_activations_only():
    good = confusion(np.array([2, 2]), np.array([2, 2]))
    half = confusion(np.array([2, 0]), np.array([2, 2]))
    per_tile = {
        "base": {"A-1": half, "B-1": half, "C-1": good},
        "fix": {"A-1": good, "B-1": half, "C-1": half},
    }
    assert diagnose.gains(per_tile, ["A", "B"]) == {"fix": pytest.approx(0.25)}


def test_probabilities_are_stored_as_bytes_and_give_the_same_classes():
    prob = np.array([[[0.2, 0.1]], [[0.7, 0.1]], [[0.1, 0.8]]], "float32")
    kept = diagnose.pack(prob)
    assert kept.dtype == np.uint8 and kept.shape == (2, 1, 2)
    assert diagnose.classes(kept).tolist() == [[1, 2]]


def test_read_aux_marks_holes_instead_of_filling_them(monkeypatch):
    area = Area("t", "t", "t", (105.0, 16.0, 105.003, 16.003), 32648)
    shape = sentinel.grid(area)[1]
    cut = (..., slice(0, 20), slice(0, 20))
    monkeypatch.setattr(data, "_place", lambda tile: (None, area, cut))

    def layer(area, collection, asset, resampling, src_nodata=None, keep=None):
        if collection == "jrc-gsw":
            raise context.MissingAux("aux_missing: no item")
        out = np.full(shape, 40.0 if collection == "esa-worldcover" else 3.0, "float32")
        out[:, 10:] = np.nan
        return out

    monkeypatch.setattr(context, "_sparse_layer", layer)
    cover, slope, occurrence = diagnose.read_aux("t")
    assert (cover[:, :10] == 40).all() and (cover[:, 10:] == 0).all()
    assert (slope[:, :9] == 0).all() and (slope[:, 9:] == 255).all()  # 9: no neighbour
    assert (occurrence == 255).all()


class Darkness:
    """Session stand-in: flood wherever normalised post_vh is low."""

    def get_inputs(self):
        return [type("I", (), {"name": "input"})]

    def run(self, _, feeds):
        x = feeds["input"]
        flood = np.where(x[:, 3] < -0.5, 20.0, -20.0)
        return [np.stack([-flood, np.full_like(flood, -50), flood], 1).astype("float32")]


def fake_tile(k):
    label = np.zeros((1024, 1024), "uint8")
    label[100 : 300 + 50 * k, 100:300] = 2
    seen = np.where(label == 2, -24.0, -12.0)
    seen[600:700, 600:700] = -24  # false flood on cropland
    out = np.empty((5, 1024, 1024), "uint8")
    for i, db in enumerate((-6.0, -12.0, -6.0, seen)):
        out[i] = data.quantize(np.asarray(10 ** (np.asarray(db) / 10)))
    out[4] = label
    return out


@pytest.mark.parametrize("expected", [1.0, 0.0])
def test_main_from_end_to_end_without_opening_vn_dev(tmp_path, monkeypatch, expected):
    val = data.split_tiles("val")
    event = val[0].split("-")[0]
    names = sorted(t for t in val if t.startswith(event + "-"))[:3]
    tiles = {n: fake_tile(k) for k, n in enumerate(names)}
    folder, trained, work = tmp_path / "data", tmp_path / "train", tmp_path / "out"
    folder.mkdir()
    (trained / "full").mkdir(parents=True)
    data.write_split("val", tiles, folder)
    torch.manual_seed(0)
    model = train.build_model(None)
    torch.save({"model": model.state_dict()}, trained / "full/checkpoint.pt")
    counts = {n: confusion(t[4], t[4]).tolist() for n, t in tiles.items()}
    (trained / "full/val_per_tile.json").write_text(json.dumps(counts), "utf-8")
    Session(folder, "data", elapsed0=0).write(finished=True)
    Session(trained, "train", elapsed0=0).write(finished=True)

    def aux(tile):
        out = np.zeros((3, 1024, 1024), "uint8")
        out[0] = 40
        out[0, :, 900:] = 0
        return out

    opened = []
    load = data.load_split

    def load_split(split, *args, **kwargs):
        opened.append(split)
        return load(split, *args, **kwargs)

    monkeypatch.setattr(data, "load_split", load_split)
    monkeypatch.setattr(data, "DEV_LOG", tmp_path / "dev_uses.csv")
    monkeypatch.setattr(data, "download", lambda tiles, layers: None)
    product = "S1A_IW_GRDH_1SDV_{}T000000_x"
    dates = {"pre": [product.format("20210101")], "post": [product.format("20210413")]}
    monkeypatch.setattr(data, "_catalog", lambda: dict.fromkeys(names, dates))
    monkeypatch.setattr(diagnose, "read_aux", aux)
    monkeypatch.setattr(diagnose.ort, "InferenceSession", lambda path: Darkness())
    monkeypatch.setattr(diagnose, "COUNTED", 1)
    dim = data.quantize(np.array(10**-1.9))  # -19 dB
    maps = [confusion(np.where(t[3] < dim, 2, 0), t[4]) for t in tiles.values()]
    iou = flood_iou(np.sum(maps, axis=0))
    assert iou
    monkeypatch.setattr(diagnose, "EXPECTED", iou if expected else 0.0)
    validate, before_e0 = train.validate, {}

    def watched(*args):
        before_e0.update(json.loads((work / "diagnosis.json").read_text("utf-8")))
        return validate(*args)

    monkeypatch.setattr(train, "validate", watched)

    out = diagnose.main(work, folder, trained)

    assert opened == ["val"] and not data.DEV_LOG.exists()
    progress = json.loads((work / "progress.json").read_text("utf-8"))
    assert out == json.loads((work / "diagnosis.json").read_text("utf-8"))
    assert progress["job"] == "diagnose" and progress["finished"] == bool(expected)
    assert ("error" in progress) != bool(expected)
    assert before_e0["rows"] == out["rows"] and "e0" not in before_e0
    assert out["checks"]["edge_activations"]
    assert out["counted"] == [event] and out["val_macro"]["onnx"] == pytest.approx(iou)
    rows = out["rows"]
    assert set(rows) == {
        "threshold", "permanent", "edge", "cropland_fp", "small", "small_rule",
        "missed_dark", "missed_bright",
    }  # fmt: skip
    assert rows["cropland_fp"]["gain"] == pytest.approx(1 - iou)
    assert rows["cropland_fp"]["per_activation"][event] == pytest.approx(1 - iou)
    assert out["land_cover"]["cropland"]["fp"] == 30_000
    assert out["by_days"]["61-200"]["tiles"] == 3 and out["by_period"]["<=2021"]["tiles"] == 3
    assert out["e0"]["ema"] == 1 and 0 <= out["e0"]["raw"] <= 1
    kept = load("val", work / "prob")
    assert list(kept) == names and kept[names[0]].shape == (2, 1024, 1024)
    np.testing.assert_array_equal(load("val", work / "aux")[names[0]], aux(names[0]))
