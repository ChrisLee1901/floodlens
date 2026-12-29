import hashlib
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


def cm(tp, fp, fn):
    c = np.zeros((4, 4), "int64")
    c[2, 2], c[0, 2], c[2, 0] = tp, fp, fn
    return c


def test_model_gate_resamples_whole_events_not_tiles():
    # one event has 30 tiles where the new model wins; four small events where it loses a little
    old = {f"EMSR1-1-{k}": cm(50, 0, 50) for k in range(30)}
    new = {f"EMSR1-1-{k}": cm(60, 0, 40) for k in range(30)}
    for e in range(2, 6):
        old[f"EMSR{e}-1-0"], new[f"EMSR{e}-1-0"] = cm(500, 0, 500), cm(480, 0, 520)
    gate = evaluate.model_gate(new, old)
    assert gate["events"] == 5 and gate["tiles"] == 34
    assert gate["difference"]["value"] > 0
    lo, hi = gate["difference"]["ci95"]
    assert lo < 0 < hi and not gate["passed"]  # by tile the lower bound would be above 0
    by_tile = evaluate.paired_bootstrap_ci(list(new.values()), list(old.values()))
    assert by_tile is not None and by_tile[0] > 0

    better = {t: cm(c[2, 2] + 10, 0, c[2, 0] - 10) for t, c in old.items()}
    assert evaluate.model_gate(better, old)["passed"]
    assert not evaluate.model_gate(old, old)["passed"]  # equal is not better
    with pytest.raises(ValueError):
        evaluate.model_gate(new, dict(list(old.items())[1:]))


def test_the_old_model_is_the_released_probe_and_its_hash_is_checked(tmp_path, monkeypatch):
    assert evaluate.OLD_FP32["sha256"].startswith("4218ec27")
    assert evaluate.OLD_FP32["url"].endswith("/model-probe-v0/model-fp32.onnx")
    good = tmp_path / "old.onnx"
    good.write_bytes(b"model")
    entry = {"url": good.as_uri(), "sha256": hashlib.sha256(b"model").hexdigest()}
    monkeypatch.setattr(evaluate, "OLD_FP32", entry)
    assert evaluate.old_model(tmp_path / "x").read_bytes() == b"model"
    entry["sha256"] = "0" * 64
    with pytest.raises(RuntimeError, match="SHA-256"):
        evaluate.old_model(tmp_path / "y")


@pytest.mark.parametrize(
    "val, dev, opened, passed",
    [
        (
            (0.002, 0.001),
            (0.004, 0.0),
            ["per_channel"],
            "per_channel",
        ),  # a later, better rung is not looked at
        ((0.002, 0.001), (0.02, 0.01), ["per_channel", "head_fp32"], "head_fp32"),
        (
            (0.02, 0.001),
            (0.0, 0.004),
            ["head_fp32"],
            "head_fp32",
        ),  # failed on val: vn_dev stays shut
        ((0.002, 0.001), (0.02, 0.02), ["per_channel", "head_fp32"], None),
        ((0.02, 0.02), (0.0, 0.0), [], None),
    ],
)
def test_ladder_stops_at_the_first_rung_that_passes_val_then_vn_dev(val, dev, opened, passed):
    looked = []

    def gate(variant):
        looked.append(variant)
        return dict(zip(evaluate.INT8, dev, strict=True))[variant]

    name, losses = evaluate.walk_ladder(dict(zip(evaluate.INT8, val, strict=True)), gate)
    assert name == passed and looked == opened and list(losses) == opened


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


@pytest.mark.parametrize("limit, better", [(1.0, True), (-1.0, True), (1.0, False)])
def test_main_end_to_end(model, tmp_path, monkeypatch, limit, better):
    monkeypatch.setattr(data, "DEV_LOG", tmp_path / "dev_uses.csv")
    monkeypatch.setattr(evaluate, "CALIBRATION", 2)
    torch.manual_seed(1)
    old = evaluate.export(train.build_model(None), tmp_path / "old.onnx")
    monkeypatch.setattr(evaluate, "old_model", lambda folder: old)
    real_gate = evaluate.model_gate
    # two untrained models: the verdict is set here, the numbers are real
    monkeypatch.setattr(
        evaluate, "model_gate", lambda new, old: real_gate(new, old) | {"passed": better}
    )
    vn_dev_limit = limit  # -1: every rung passes val and fails on vn_dev
    monkeypatch.setattr(evaluate, "passes", lambda loss, where: where == "val" or vn_dev_limit > 0)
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
    assert result["model_gate"]["passed"] is better and result["model_gate"]["tiles"] == 1
    val_raw = json.loads((out / "val_per_tile.json").read_text())
    assert set(val_raw) >= {"fp32", "old_fp32"} and (out / "model-fp32.onnx").exists()
    assert json.loads((out / "progress.json").read_text())["finished"]
    if not better:
        assert not data.DEV_LOG.exists()  # vn_dev stays closed
        assert result["vn_dev"] == {"tiles": 0, "scores": {}}
        assert result["int8_ladder"]["passed"] is None
        assert not (out / "model-int8.onnx").exists()
        return
    assert result["vn_dev"]["tiles"] == 2
    tried = ["per_channel"] if limit > 0 else ["per_channel", "head_fp32"]
    names = {f"int8_{v}" for v in tried}
    assert set(result["vn_dev"]["scores"]["all"]) == {"fp32", "change_rule", "otsu"} | names
    ladder = result["int8_ladder"]
    assert ladder["passed"] == ("per_channel" if limit > 0 else None)
    assert set(ladder["val"]) == set(evaluate.INT8)  # val loss is reported for both
    assert list(ladder["vn_dev_loss"]) == tried
    assert all(ladder["vn_dev_loss"][v]["ci95"] for v in tried)
    assert ladder["earlier"]["per_tensor"]["vn_dev_loss"]["value"] == pytest.approx(
        0.01547, abs=1e-5
    )
    raw = json.loads((out / "per_tile.json").read_text())
    assert np.array(raw[data.split_tiles("vn_dev")[0]]["all"]["int8_per_channel"]).shape == (4, 4)
    assert (out / "model-int8.onnx").exists() == (limit > 0)
    assert (out / "model-int8-head_fp32.onnx").exists() and (out / "sample_input.bin").exists()
    log = data.DEV_LOG.read_text().splitlines()[1:]
    assert "criterion 2" in log[0]
    assert len(log) == 1 + len(tried)
    assert all(v in line for v, line in zip(tried, log[1:], strict=True))
