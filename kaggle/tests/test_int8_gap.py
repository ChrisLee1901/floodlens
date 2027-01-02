import json
import tomllib

import int8_gap
import numpy as np
import pytest
import torch
import train
from export import export
from session import Session

import data

CHANNELS = tomllib.loads(train.INPUTS.read_text("utf-8"))["stats"]


def inputs(tmp_path):
    """The mounted outputs: tiles, the stats parts of both splits and an untrained 8-channel run."""
    tiles_dir, run = tmp_path / "data", tmp_path / "sweep" / "a1_screen"
    val = data.split_tiles("val")
    event = val[0].split("-")[0]
    names = {
        "train": data.split_tiles("train", 2),
        "val": [t for t in val if t.startswith(event + "-")][:3],  # val_macro needs three
        "dry_train": next(iter(data._dry_passes().values())).names[:1],
    }
    label = np.zeros((1024, 1024), "uint8")
    label[100:300, 100:300] = 2
    rng = np.random.default_rng(0)
    tiles_dir.mkdir()
    for split, ids in names.items():
        tile = np.concatenate([rng.integers(1, 256, (4, 1024, 1024)).astype("uint8"), label[None]])
        data.write_split(split, dict.fromkeys(ids, tile), tiles_dir)
        part = tmp_path / f"aux_stats_{split}" / "stats"
        part.mkdir(parents=True)
        layer = np.full((4, 1024, 1024), 100, "uint8")
        data.write_split(split, dict.fromkeys(ids, layer), part)
    Session(tiles_dir, "data", elapsed0=0).write(finished=True)
    run.mkdir(parents=True)
    torch.manual_seed(0)
    model = train.build_model(None, channels=8)
    export(model, run / "model-fp32.onnx", 8)
    env = {"commit": "abc", "val_tiles": 3, "settings": {"channels": CHANNELS}}
    env["splits_sha256"] = int8_gap.hashlib.sha256(data.SPLITS.read_bytes()).hexdigest()
    (run / "env.json").write_text(json.dumps(env), "utf-8")
    parts = [tmp_path / f"aux_stats_{s}" for s in ("train", "val")]
    return model, tiles_dir, run.parent, parts


def trained_score(model, tiles_dir, parts):
    """val_macro as training counts it: torch, train.validate."""
    val = data.load_split("val", tiles_dir)
    aux = {"stats": data.load_split("val", parts[1] / "stats")}
    return train.scores(train.validate(model, val, torch.device("cpu"), aux, CHANNELS))[0]


@pytest.mark.parametrize(
    "verdicts, chosen", [([True], "per_channel"), ([False, False], None), (None, None)]
)
def test_fp32_and_int8_are_scored_as_training_did(tmp_path, monkeypatch, verdicts, chosen):
    model, tiles_dir, swept, parts = inputs(tmp_path)
    want = trained_score(model, tiles_dir, parts)
    # None: the control fails, and nothing is quantised
    monkeypatch.setattr(int8_gap, "EXPECTED", want if verdicts else want + 0.01)
    monkeypatch.setattr(int8_gap, "CALIBRATION", 2)
    plan = iter(verdicts or [])
    monkeypatch.setattr(int8_gap, "passes", lambda loss: next(plan))
    real, opened = data.load_split, set()

    def load_split(split, folder, purpose=None):
        opened.add(split)
        return real(split, folder, purpose)

    monkeypatch.setattr(data, "load_split", load_split)
    out = tmp_path / "out"
    result = int8_gap.main(out, tiles_dir, swept, parts, tmp_path / "unpacked")

    assert result == json.loads((out / "int8_gap.json").read_text("utf-8"))
    assert opened == {"train", "val"}
    assert result["fp32"]["val_macro"] == pytest.approx(want, abs=1e-9)
    progress = json.loads((out / "progress.json").read_text("utf-8"))
    assert progress["finished"] is bool(verdicts)
    assert ("error" in progress) is not bool(verdicts)
    assert result["control"]["ok"] is bool(verdicts)
    assert result["chosen"] == chosen
    tried = list(result["int8"])
    assert tried == ["per_channel", "head_fp32"][: len(verdicts or [])]
    for rung in result["int8"].values():
        assert rung["loss"] == pytest.approx(result["fp32"]["val_macro"] - rung["val_macro"])
    raw = json.loads((out / "val_per_tile.json").read_text("utf-8"))
    assert list(raw) == ["fp32", *(f"int8_{v}" for v in tried)]


def test_the_limit_is_the_plans():
    assert int8_gap.passes(0.03) and not int8_gap.passes(0.0301)
