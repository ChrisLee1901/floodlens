import json
import tomllib
from types import SimpleNamespace
from typing import Any

import infer_v2
import numpy as np
import pytest
import torch
import train
from export import export

import data
from floodlens import sentinel
from floodlens.context import Context

CHANNELS = tomllib.loads(train.INPUTS.read_text("utf-8"))["stats"]
PUBLISHED = {r["scene"]: r for r in json.loads(infer_v2.DRY.read_text("utf-8"))["passes"]}


@pytest.fixture
def mounted(tmp_path, monkeypatch):
    """The mounted outputs around a model of one 1x1 convolution: whatever the windows, its map is
    the same. `run(out, previous)` returns progress.json."""
    val = data.split_tiles("val")
    event = val[0].split("-")[0]
    names = {
        "train": data.split_tiles("train", 2),
        "val": [t for t in val if t.startswith(event + "-")][:3],  # val_macro needs three
        "dry_train": next(iter(data._dry_passes().values())).names[:1],
    }
    label = np.zeros((1024, 1024), "uint8")
    label[100:300, 100:300] = 2
    codes = np.where(label == 2, 90, 150) + np.random.default_rng(0).integers(0, 50, label.shape)
    tile = np.stack([codes] * 4 + [label]).astype("uint8")
    for split, ids in names.items():
        (tmp_path / "data").mkdir(exist_ok=True)
        data.write_split(split, dict.fromkeys(ids, tile), tmp_path / "data")
        part = tmp_path / f"aux_stats_{split}" / "stats"
        part.mkdir(parents=True)
        layer = np.full((4, 1024, 1024), 100, "uint8")
        data.write_split(split, dict.fromkeys(ids, layer), part)
    (tmp_path / "diagnose/aux").mkdir(parents=True)
    layers = np.stack([np.full(label.shape, v, "uint8") for v in (40, 3, 255)])
    layers[2, 0, :2] = (80, 20)  # permanent water, and not; unknown elsewhere
    data.write_split("val", dict.fromkeys(names["val"], layers), tmp_path / "diagnose/aux")

    model = torch.nn.Conv2d(8, 3, 1)
    with torch.no_grad():
        model.weight.zero_()
        model.weight[2, 2] = -5.0  # dark is flood
        model.bias = torch.nn.Parameter(torch.tensor([0.0, -9.0, 0.0]))
    swept = tmp_path / "sweep" / infer_v2.RUN
    swept.mkdir(parents=True)
    fp32 = export(model, swept / "model-fp32.onnx", 8)
    env = {"commit": "abc", "val_tiles": 3, "train_tiles": 3, "dry_train_tiles": 1}
    env |= {"settings": {"channels": CHANNELS}, "splits_sha256": infer_v2._sha256(data.SPLITS)}
    (swept / "env.json").write_text(json.dumps(env), "utf-8")

    tiles = data.load_split("val", tmp_path / "data")
    aux = {"stats": data.load_split("val", tmp_path / "aux_stats_val/stats")}
    cpu = torch.device("cpu")
    trained = train.scores(train.validate(model, tiles, cpu, aux, CHANNELS))[0]
    monkeypatch.setattr(infer_v2, "FP32", infer_v2._sha256(fp32))
    monkeypatch.setattr(infer_v2, "EXPECTED", trained)
    monkeypatch.setattr(infer_v2.diagnose, "COUNTED", 1)
    product = "S1A_IW_GRDH_1SDV_20201011T000000_x"
    monkeypatch.setattr(data, "_catalog", lambda: {n: {"post": [product]} for n in names["val"]})

    seen = {"rules": [], "opened": set()}

    def score_pass(scene, area, models, keep: Any = None):
        want = PUBLISHED[scene.id]
        scores = {m: want["scores"]["all"][m] for m in ("change_rule", "otsu")}
        if models:
            ((name, (_, channels, rules)),) = models.items()
            assert channels == CHANNELS
            seen["rules"].append(rules)
            scores[name] = {"cropland": 100, "raw": 2, "final": 1}
            flat = np.zeros((4, 4), bool)
            ctx = Context(flat, flat, flat.astype("uint8"), np.zeros((9, 4, 4), bool))
            keep({name: np.full((3, 4, 4), 1 / 3, "float32")}, ctx, ~flat)
        return {"scene": scene.id, "reference": want["reference"], "scores": {"all": scores}}

    monkeypatch.setattr(infer_v2.probe_rice, "score_pass", score_pass)
    monkeypatch.setattr(infer_v2.probe_rice, "load_layers", lambda *a: {})
    real = data.load_split

    def load_split(split, folder, purpose=None):
        seen["opened"].add(split)
        return real(split, folder, purpose)

    monkeypatch.setattr(data, "load_split", load_split)
    parts = [tmp_path / f"aux_stats_{s}" for s in ("train", "val")]

    def run(out, previous=None):
        args = (tmp_path / "data", tmp_path / "sweep", parts, tmp_path / "diagnose", previous)
        return infer_v2.main(tmp_path / out, *args, tmp_path / "unpacked")

    return SimpleNamespace(run=run, seen=seen, val=names["val"], label=label)


def stored(out):
    return json.loads((out / "infer_v2.json").read_text("utf-8"))


def test_the_whole_run(mounted, tmp_path):
    assert mounted.run("out")["finished"]
    out = tmp_path / "out"
    result = stored(out)
    assert mounted.seen["opened"] == {"train", "val"}
    assert result["control"]["ok"] and result["chosen"] == "per_channel"
    # no window changes a 1x1 convolution: the defaults stay
    assert result["cfg"] == {"overlap": 64, "tta": False}
    assert list(result["overlap"]) == ["64", "128", "256"] and len(result["tta"]["folds"]) == 5
    assert result["crop_shift"]["changed"] == 0 and result["crop_shift"]["ok"]
    assert result["saved"]["val_macro"] == pytest.approx(result["overlap"]["64"]["val_macro"])
    assert result["days"] == dict.fromkeys(mounted.val, "2020-10-11")

    prob = data.load_split("val", out / "prob")[mounted.val[0]]
    assert prob.shape == (3, 1024, 1024) and prob.dtype == np.float16
    label, valid, slope, permanent, cropland = data.load_split("val", out / "aux")[mounted.val[0]]
    np.testing.assert_array_equal(label, mounted.label)
    assert valid.all() and (slope == 3).all() and cropland.all()
    assert permanent[0, :3].tolist() == [1, 0, 255]

    assert len(mounted.seen["rules"]) == 8
    assert all("flood_threshold" not in r and r["overlap"] == 64 for r in mounted.seen["rules"])
    assert result["dry_fp"]["all"]["int8"]["dry_fp_raw"] == 0.02
    assert "flood_threshold" not in result["dry_fp"]["postprocess"]
    with np.load(out / "dry" / f"{next(iter(PUBLISHED))}.npz") as f:
        assert f["prob"].dtype == np.float16
        assert set(f) == {"prob", "valid", "permanent", "cropland", "slope", "seasonal"}


def test_a_later_session_goes_on_from_the_results_of_the_first(mounted, tmp_path, monkeypatch):
    real, calls = data.write_split, []

    def cut_off(split, tiles, folder):
        calls.append(folder.name)
        if len(calls) == 4:  # the second tile has its probabilities but not its layers
            raise infer_v2.OutOfTime
        real(split, tiles, folder)

    monkeypatch.setattr(data, "write_split", cut_off)
    first = mounted.run("one")
    assert not first["finished"] and "error" not in first and "left" not in first

    monkeypatch.setattr(data, "write_split", real)
    monkeypatch.setattr(infer_v2, "score", None)  # a second scoring would fail
    monkeypatch.setattr(infer_v2, "quantise", None)
    last = mounted.run("two", tmp_path / "one")
    assert last["finished"] and last["session"] == 2
    assert len(data.load_split("val", tmp_path / "two/prob")) == 3
    assert len(stored(tmp_path / "two")["sessions"]) == 2


def test_results_of_other_code_are_not_taken_over(mounted, tmp_path, monkeypatch):
    monkeypatch.setattr(infer_v2, "LAST", -1)
    mounted.run("one")
    body = stored(tmp_path / "one")
    body["same"]["infer"] = "other"
    body["control"] = {"ok": False}
    (tmp_path / "one/infer_v2.json").write_text(json.dumps(body), "utf-8")
    mounted.run("two", tmp_path / "one")
    assert "control" not in stored(tmp_path / "two")


def test_a_wrong_control_stops_before_quantising(mounted, tmp_path, monkeypatch):
    monkeypatch.setattr(infer_v2, "EXPECTED", infer_v2.EXPECTED + 0.01)
    monkeypatch.setattr(infer_v2, "quantise", None)
    end = mounted.run("out")
    assert not end["finished"] and "control failed" in end["error"]
    assert not stored(tmp_path / "out")["control"]["ok"]


def test_int8_over_the_limit_tries_the_fp32_head_and_then_stops(mounted, tmp_path, monkeypatch):
    monkeypatch.setattr(infer_v2, "MAX_LOSS", -1.0)
    end = mounted.run("out")
    result = stored(tmp_path / "out")
    assert "INT8 loses more" in end["error"] and not end["finished"]
    assert list(result["int8"]) == ["per_channel", "head_fp32"]
    assert result["dry_control"] == [] and result["overlap"] == {}


def test_a_failed_read_is_tried_in_one_more_session(mounted, tmp_path, monkeypatch):
    def unreadable(*a, **k):
        raise sentinel.ReadFailed("read_failed: rate limited")

    monkeypatch.setattr(infer_v2.probe_rice, "score_pass", unreadable)
    one = mounted.run("one")
    assert "left" in one and "error" not in one and not one["finished"]
    two = mounted.run("two", tmp_path / "one")
    assert "two sessions" in two["error"]


def test_changed_dry_images_stop_the_run_before_the_long_part(mounted, tmp_path, monkeypatch):
    other = {"scene": "x", "reference": "x", "scores": {"all": {}}}
    monkeypatch.setattr(infer_v2.probe_rice, "score_pass", lambda *a, **k: other)
    assert "control failed" in mounted.run("out")["error"]
    assert stored(tmp_path / "out")["overlap"] == {}


def test_another_option_must_add_the_gain():
    assert infer_v2.pick({64: 0.400, 128: 0.4049, 256: 0.39}, 64) == 64
    assert infer_v2.pick({64: 0.400, 128: 0.406, 256: 0.407}, 64) == 256
    assert infer_v2.pick({False: 0.4, True: 0.406}, False) is True


def test_folds_are_the_activations_by_name_mod_five():
    def tile(hit):
        c = np.zeros((4, 4), "int64")
        c[2, 2], c[2, 0] = hit, 10_000 - hit
        return c

    hits = {f"EMSR{i}": 1000 * i for i in range(1, 8)}
    out = infer_v2.summary({f"{e}-1-{k}": tile(h) for e, h in hits.items() for k in range(3)})
    assert list(out["per_activation"]) == sorted(hits)
    assert out["folds"] == pytest.approx([0.35, 0.45, 0.3, 0.4, 0.5])  # 1+6, 2+7, 3, 4, 5
    assert out["val_macro"] == pytest.approx(0.4)


def test_changed_counts_the_valid_pixels_that_move_with_the_windows():
    def probs(x):  # flood on the left half of whatever it is given
        flood = np.zeros(x.shape[1:], "float32")
        flood[:, : x.shape[2] // 2 + (x.shape[2] == 400) * 10] = 1
        return np.stack([1 - flood, 0 * flood, flood])

    valid = np.ones((600, 600), bool)
    valid[:200] = False
    got = infer_v2.changed(probs, np.zeros((8, 600, 600), "float32"), valid, 50)
    assert got.tolist() == [10 * 300, 300 * 400, 10 * 250, 250 * 300]
