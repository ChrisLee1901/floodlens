import json

import evaluate
import numpy as np
import onnxruntime as ort
import pytest
import session
import torch
import train
from session import Session

import data
from floodlens.infer import predict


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


def test_int8_variants_are_tried_in_the_fixed_order_until_the_loss_is_small():
    tried = []

    def quantise(name):
        tried.append(name)
        return name

    ious = {"per_tensor": 0.60, "per_channel": 0.695, "head_fp32": 0.70}
    name, _, table = evaluate.choose_int8(0.70, quantise, lambda s: ious[s])
    assert name == "per_channel" and tried == ["per_tensor", "per_channel"]
    assert table["per_tensor"]["loss"] == pytest.approx(0.10)
    # none is good enough: take the least bad and say so
    name, _, table = evaluate.choose_int8(0.90, quantise, lambda s: ious[s])
    assert name == "head_fp32" and len(table) == 3


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return train.build_model(None).eval()


def test_export_matches_torch_and_int8_runs(model, tmp_path):
    path = evaluate.export(model, tmp_path / "fp32.onnx")
    s = ort.InferenceSession(path)
    assert [(i.name, i.shape, i.type) for i in s.get_inputs()] == [
        ("input", ["n", 4, 512, 512], "tensor(float)")
    ]
    assert [(o.name, o.shape) for o in s.get_outputs()] == [("logits", ["n", 3, 512, 512])]
    x = np.random.default_rng(0).normal(size=(2, 4, 512, 512)).astype("float32")
    with torch.no_grad():
        want = model(torch.from_numpy(x)).numpy()
    np.testing.assert_allclose(np.asarray(s.run(None, {"input": x})[0]), want, atol=1e-3)

    for name in evaluate.INT8:
        small = evaluate.quantise(path, tmp_path / f"{name}.onnx", name, [x[:1]])
        assert small.stat().st_size < 25e6 < path.stat().st_size
        prob = predict(ort.InferenceSession(small), x[0])
        assert prob.shape == (3, 512, 512) and np.isfinite(prob).all()


def test_main_refuses_a_baseline_that_is_not_the_one_from_the_sweep(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data/baseline.toml").write_text("[change_rule]\nvh_max = -99\ndrop_min = 3\n")
    with pytest.raises(RuntimeError, match="baseline.toml"):
        evaluate.main(tmp_path / "out", tmp_path / "data", tmp_path / "train")


def test_main_end_to_end(model, tmp_path, monkeypatch):
    monkeypatch.setattr(data, "DEV_LOG", tmp_path / "dev_uses.csv")
    monkeypatch.setattr(evaluate, "CALIBRATION", 2)
    folder, trained = tmp_path / "data", tmp_path / "train"
    folder.mkdir()
    trained.mkdir()
    (folder / "baseline.toml").write_bytes(data.Path("configs/baseline.toml").read_bytes())
    for split, n in (("train", 2), ("val", 1), ("vn_dev", 2)):
        tile = dev_like(label_square())
        tile = tile if split == "vn_dev" else tile[:5]
        data.write_split(split, dict.fromkeys(data.split_tiles(split, n), tile), folder)
    torch.save({"model": model.state_dict(), "epoch": 1}, trained / "best.pt")
    for path, job in ((folder, "data"), (trained, "train")):
        monkeypatch.setattr(session, "COMMIT", f"{job}-commit")
        Session(path, job, elapsed0=0).write(finished=True)

    result = evaluate.main(tmp_path / "out", folder, trained)
    out = tmp_path / "out"
    assert result == json.loads((out / "evaluation.json").read_text())
    assert result["commits"]["data"] == "data-commit"
    assert result["commits"]["train"] == "train-commit" and "evaluate" in result["commits"]
    assert result["vn_dev"]["tiles"] == 2
    assert set(result["vn_dev"]["scores"]["all"]) == {"fp32", "int8", "change_rule", "otsu"}
    assert set(result["models"]) == {"fp32", "int8"} and result["models"]["int8"]["bytes"] < 25e6
    assert result["int8_loss_vn_dev"]["value"] is not None
    raw = json.loads((out / "per_tile.json").read_text())
    assert np.array(raw[data.split_tiles("vn_dev")[0]]["all"]["fp32"]).shape == (4, 4)
    assert (out / "model-int8.onnx").exists() and (out / "sample_input.bin").exists()
    assert len(data.DEV_LOG.read_text().splitlines()) == 2
    assert json.loads((out / "progress.json").read_text())["finished"]
