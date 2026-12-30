import json

import evaluate
import numpy as np
import onnxruntime as ort
import pytest
import torch
import train
from session import Session

import data


def dev_like(label, gfm=None, geoid_pre=-12):
    """(10, H, W) in DEV_BANDS order: flood pixels fall from -12 to -24 dB, the rest stay."""
    h = label.shape
    flood = label == 2
    pre = [np.full(h, -6.0), np.full(h, -12.0)]
    post = [np.where(flood, -16.0, -6), np.where(flood, -24.0, -12)]
    geoid = [np.full(h, -6.0), np.full(h, float(geoid_pre)), *post]
    q = [data.quantize(10 ** (np.stack(p) / 10)) for p in (pre + post, geoid)]
    gfm = np.zeros(h, "uint8") if gfm is None else gfm
    return np.concatenate([q[0], label[None], q[1], gfm[None]]).astype("uint8")


class Darkness:
    """Session stand-in: flood wherever normalised post_vh is low."""

    def get_inputs(self):
        return [type("I", (), {"name": "input"})]

    def run(self, _, feeds):
        x = feeds["input"]
        flood = np.where(x[:, 3] < -0.5, 20.0, -20.0)
        return [np.stack([-flood, np.full_like(flood, -50), flood], 1).astype("float32")]


def label_square(size=512):
    label = np.zeros((size, size), "uint8")
    label[100:300, 100:300] = 2
    return label


def test_scores_every_method_on_the_same_pixels():
    label = label_square()
    label[-10:] = 255
    gfm = np.zeros(label.shape, "uint8")
    gfm[:, :200] = 255  # not judged
    gfm[100:300, 200:250] = 1  # half of the flood it judged
    tile = dev_like(label, gfm)
    tile[0:2, 0, :] = 0  # no "before" image on the first row
    out = evaluate.score_tile(tile, {"fp32": Darkness()}, (-19, 3), flood_threshold=0.5)

    everywhere = {m: out["all"][m] for m in ("fp32", "change_rule", "otsu")}
    assert {c.sum() for c in everywhere.values()} == {501 * 512}
    assert evaluate.flood_iou(everywhere["fp32"]) == 1
    assert evaluate.flood_iou(everywhere["otsu"]) == pytest.approx(1, abs=0.05)
    assert "gfm" not in out["all"]  # it has no answer on part of these pixels
    judged = out["gfm_judged"]
    assert {c.sum() for c in judged.values()} == {501 * 312}
    assert evaluate.flood_iou(judged["gfm"]) == pytest.approx(0.5)
    assert set(judged) == {"fp32", "change_rule", "otsu", "gfm"}
    assert set(out["geoid_pair"]) == {"fp32", "change_rule", "otsu"}


def test_summary_has_paired_intervals_against_the_baseline():
    label = label_square()
    tiles = {}
    for k in range(6):
        t = label.copy()
        t[: 100 + 20 * k] = 0
        tiles[f"t{k}"] = dev_like(t)
    per_tile = {
        n: evaluate.score_tile(t, {"fp32": Darkness()}, (-23, 6), 0.5) for n, t in tiles.items()
    }
    s = evaluate.summarise(per_tile)["all"]
    diff = s["fp32"]["minus_change_rule"]
    want = s["fp32"]["flood_iou"] - s["change_rule"]["flood_iou"]
    assert diff["value"] == pytest.approx(want) and want > 0
    assert diff["ci95"][0] <= want <= diff["ci95"][1]
    assert s["fp32"]["ci95"] and s["change_rule"]["precision"] == 1
    json.dumps(s)


def test_val_is_scored_by_the_live_threshold_and_by_argmax():
    class Unsure:
        """Flood wins everywhere, with a probability under the live rule's threshold."""

        def get_inputs(self):
            return [type("I", (), {"name": "input"})]

        def run(self, _, feeds):
            n, _, h, w = feeds["input"].shape
            return [
                np.broadcast_to(np.array([1.0, 0.9, 1.1], "float32")[:, None, None], (n, 3, h, w))
            ]

    tile = dev_like(label_square())[:5]
    live, argmax = evaluate.score_val(Unsure(), {"a": tile}, flood_threshold=0.5)
    assert live["a"][:, 2].sum() == 0
    assert argmax["a"][:, 2].sum() == 512 * 512


@pytest.mark.parametrize("name", ["", "A"])
def test_main_refuses_to_run_without_a_selected_run(tmp_path, monkeypatch, name):
    monkeypatch.setattr(evaluate, "V1", name)
    with pytest.raises(RuntimeError, match="set V1"):
        evaluate.main(tmp_path / "out", tmp_path / "data", tmp_path / "train")


def test_main_refuses_a_baseline_that_is_not_the_one_from_the_sweep(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate, "V1", "full")
    (tmp_path / "data").mkdir()
    (tmp_path / "data/baseline.toml").write_text("[change_rule]\nvh_max = -99\ndrop_min = 3\n")
    with pytest.raises(RuntimeError, match="baseline.toml"):
        evaluate.main(tmp_path / "out", tmp_path / "data", tmp_path / "train")


def inputs(tmp_path, run):
    """The mounted outputs of the data and train notebooks, v1 untrained."""
    folder, trained = tmp_path / "data", tmp_path / "train"
    folder.mkdir()
    (trained / run).mkdir(parents=True)
    (folder / "baseline.toml").write_bytes(data.Path("configs/baseline.toml").read_bytes())
    val = data.split_tiles("val")
    event = val[0].split("-")[0]
    names = {
        "train": data.split_tiles("train", 2),
        "val": [t for t in val if t.startswith(event + "-")][:3],  # val_macro needs three
        "vn_dev": data.split_tiles("vn_dev", 2),
        "dry_train": next(iter(data._dry_passes().values())).names[:1],
    }
    for split, tiles in names.items():
        tile = dev_like(label_square())
        tile = tile if split == "vn_dev" else tile[:5]
        data.write_split(split, dict.fromkeys(tiles, tile), folder)
    torch.manual_seed(0)
    model = train.build_model(None, pre=run != "post_only")
    torch.save({"model": model.state_dict(), "epoch": 7}, trained / run / "best.pt")
    (trained / run / "env.json").write_text(json.dumps({"commit": f"{run}-commit", "run": run}))
    for path, job in ((folder, "data"), (trained, "train")):
        Session(path, job, elapsed0=0).write(finished=True)
    return folder, trained


@pytest.mark.parametrize(
    "run, verdicts, chosen, accepted",
    [
        ("full", [True, True], "per_channel", True),
        ("full", [True, False], "per_channel", False),  # rejected on vn_dev: no other rung there
        ("post_only", [False, True, True], "head_fp32", True),
        ("full", [False, False], None, False),  # nothing passes val: vn_dev stays shut
    ],
)
def test_main_end_to_end(tmp_path, monkeypatch, run, verdicts, chosen, accepted):
    monkeypatch.setattr(data, "DEV_LOG", tmp_path / "dev_uses.csv")
    monkeypatch.setattr(evaluate, "CALIBRATION", 2)
    monkeypatch.setattr(evaluate, "V1", run)
    asked, plan = [], iter(verdicts)

    def passes(loss, where):
        asked.append(where)
        return next(plan)

    monkeypatch.setattr(evaluate, "passes", passes)
    folder, trained = inputs(tmp_path, run)
    out = tmp_path / "out"
    real_load, opened = data.load_split, []

    def load_split(split, source, purpose=None):
        opened.append(split)
        if split == "vn_dev":  # everything that val decides is on disk before the single look
            for name in ("evaluation.json", "val_per_tile.json", "sample_input.bin"):
                assert (out / name).exists()
            val = json.loads((out / "evaluation.json").read_text())["val"]
            assert {"change_rule", "otsu"} <= set(val["scores"])
        else:  # memory-mapped, not the whole split in RAM
            assert source == tmp_path / "unpacked"
        return real_load(split, source, purpose)

    monkeypatch.setattr(data, "load_split", load_split)
    result = evaluate.main(out, folder, trained, unpacked=tmp_path / "unpacked")

    assert result == json.loads((out / "evaluation.json").read_text())
    assert json.loads((out / "progress.json").read_text())["finished"]
    assert result["run"] == run and result["model_epoch"] == 7
    assert result["training"]["commit"] == result["commits"]["train"] == f"{run}-commit"
    tried = ["per_channel"] if chosen == "per_channel" else ["per_channel", "head_fp32"]
    ladder = result["int8_ladder"]
    assert ladder["chosen"] == chosen and list(ladder["val"]) == tried
    for rung in ladder["val"].values():
        assert rung["loss"] == pytest.approx(result["val"]["flood_iou"] - rung["flood_iou"])
        macro_loss = result["val"]["scores"]["fp32"]["val_macro"] - rung["val_macro"]
        assert rung["val_macro_loss"] == pytest.approx(macro_loss)
    val_raw = json.loads((out / "val_per_tile.json").read_text())
    models = ["fp32", *(f"int8_{v}" for v in tried)]
    assert set(val_raw) == {*models, *(f"{m}_argmax" for m in models), "change_rule", "otsu"}

    def pooled_and_macro(name):
        return train.scores({t: np.array(c) for t, c in val_raw[name].items()})[::-1]

    val = result["val"]
    assert val["flood_iou"] == pytest.approx(pooled_and_macro("fp32")[0])
    assert val["val_macro"] == pytest.approx(pooled_and_macro("fp32_argmax")[1])
    for v in tried:  # val_macro is by argmax, the gate's flood IoU by the live rule
        rung = ladder["val"][v]
        assert rung["flood_iou"] == pytest.approx(pooled_and_macro(f"int8_{v}")[0])
        assert rung["val_macro"] == pytest.approx(pooled_and_macro(f"int8_{v}_argmax")[1])
    # the baselines stand beside the model whether or not a rung passes
    assert set(val["scores"]) == {"fp32", "change_rule", "otsu"}
    for name, score in val["scores"].items():
        key = f"{name}_argmax" if name == "fp32" else name
        assert score["val_macro"] == pytest.approx(pooled_and_macro(key)[1])
        assert score["flood_iou"] == pytest.approx(pooled_and_macro(name)[0])
    assert val["scores"]["change_rule"]["flood_iou"] > 0.9  # the tiles are made for it
    assert "no GFM layer" in val["gfm"]
    assert (out / "model-int8.onnx").exists() == accepted
    assert (result["models"].get(f"int8_{chosen}", {}).get("file") == "model-int8.onnx") == accepted

    session = ort.InferenceSession(out / "model-fp32.onnx")
    x = np.random.default_rng(0).normal(size=(1, 4, 512, 512)).astype("float32")
    other = x.copy()
    other[:, :2] += 1
    a, b = (np.asarray(session.run(None, {"input": v})[0]) for v in (x, other))
    assert np.array_equal(a, b) == (run == "post_only")

    if chosen is None:
        assert "vn_dev" not in opened and not data.DEV_LOG.exists()
        assert result["vn_dev"] is None and asked == ["val", "val"]
        return
    assert opened.count("vn_dev") == 1 and opened[-1] == "vn_dev"
    assert asked == ["val"] * len(tried) + ["vn_dev"]
    (line,) = data.DEV_LOG.read_text().splitlines()[1:]
    assert f"v1 {run}, FP32 and INT8 {chosen}, single look" in line
    dev = result["vn_dev"]
    assert dev["tiles"] == 2 and dev["int8_accepted"] is accepted
    assert dev["int8_loss"]["ci95"]
    methods = {"fp32", f"int8_{chosen}", "change_rule", "otsu"}
    assert set(dev["scores"]["all"]) == methods
    assert set(dev["scores"]["gfm_judged"]) == methods | {"gfm"}
    raw = json.loads((out / "per_tile.json").read_text())
    assert np.array(raw[data.split_tiles("vn_dev")[0]]["all"]["fp32"]).shape == (4, 4)
