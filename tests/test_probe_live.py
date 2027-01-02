import hashlib
import json
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta

import numpy as np
import probe_live
import pytest

from floodlens import aux_layers, context, pipeline, sentinel
from floodlens.types import Scene


def test_one_pass_for_each_of_the_four_areas():
    scenes = probe_live.latest_passes()
    assert sorted(s.area for s in scenes) == sorted(sentinel.load_areas())
    assert {s.acquired.month for s in scenes} == {6}


def test_model_is_hash_checked(monkeypatch, tmp_path):
    good = tmp_path / "source.onnx"
    good.write_bytes(b"model")
    digest = hashlib.sha256(b"model").hexdigest()
    config = tmp_path / "probe.toml"
    monkeypatch.setattr(probe_live, "MODELS", tmp_path / "models")

    config.write_text(f'[fp32]\nurl = "{good.as_uri()}"\nsha256 = "{digest}"\n')
    path = probe_live.fetch_model("fp32", config)
    assert path.read_bytes() == b"model"
    good.unlink()
    assert probe_live.fetch_model("fp32", config) == path  # the local copy is used again

    path.write_bytes(b"altered")
    good.write_bytes(b"other")
    with pytest.raises(context.MissingAux, match="SHA-256"):
        probe_live.fetch_model("fp32", config)
    with pytest.raises(SystemExit, match="int8"):
        probe_live.fetch_model("int8", config)


def test_a_failing_area_is_recorded_and_the_others_still_run(tmp_path):
    def run_area(scene, area):
        if scene.area == "hue":
            raise sentinel.ReadFailed("read_failed: timeout")
        return {"total_s": 1.0}

    out = tmp_path / "timing.json"
    assert probe_live.run_all(probe_live.latest_passes(), run_area, out) is False
    result = json.loads(out.read_text("utf-8"))
    assert result["ok"] is False
    assert "timeout" in result["areas"]["hue"]["error"]
    assert result["areas"]["le-thuy"] == {"total_s": 1.0}
    assert len(result["areas"]) == 4


def test_the_probe_model_ignores_the_inference_options_of_a_newer_model(monkeypatch):
    image = np.full((2, 20, 20), 0.1, "float32")
    flat = np.zeros((20, 20), "uint8")
    ctx = context.Context(flat > 0, flat > 0, flat, np.zeros((9, 20, 20), bool))
    monkeypatch.setattr(context, "load", lambda *a: ctx)
    monkeypatch.setattr(probe_live, "find_reference", lambda scene, area: scene)
    monkeypatch.setattr(sentinel, "read_scene", lambda *a: image)
    calls = []

    def predict(*a, **options):
        calls.append((len(a), options))
        return np.full((3, 20, 20), 1 / 3, "float32")

    monkeypatch.setattr(probe_live, "predict", predict)
    scene = probe_live.latest_passes()[0]
    cfg = probe_live.load_config() | {"tta": True, "overlap": 256, "temperature": 1.5}
    probe_live.run_area(scene, sentinel.load_areas()[scene.area], None, cfg)
    assert calls == [(2, {})]


def test_v2_is_timed_on_2026_passes_whose_statistics_hold_no_autumn_2025():
    assert sorted(i.split("_")[0] for i in probe_live.V2_PASSES) == sorted(sentinel.load_areas())
    for scene_id in probe_live.V2_PASSES:
        day = date.fromisoformat(scene_id.split("_")[1][:8])
        before = aux_layers.month_start(replace(probe_live.latest_passes()[0], acquired=noon(day)))
        assert day.year == 2026
        assert before - timedelta(days=aux_layers.DAYS) >= date(2025, 12, 1)


def noon(day):
    return datetime(day.year, day.month, day.day, 12, tzinfo=UTC)


def test_peak_ram_turns_the_kib_of_linux_into_gb(tmp_path):
    status = tmp_path / "status"
    assert probe_live.peak_ram_gb(status) is None
    status.write_text("VmPeak:\t 9999999 kB\nVmHWM:\t 7812500 kB\n")
    assert probe_live.peak_ram_gb(status) == 8.0


def test_v2_passes_come_from_the_catalogue(monkeypatch):
    def find(area, start, end):
        when = datetime(start.year, start.month, start.day, tzinfo=UTC)
        ids = [i for i in probe_live.V2_PASSES if i.startswith(f"{area.id}_")]
        return [Scene(i, area.id, when, "s1a", 1, ("i",)) for i in [*ids, "another"]]

    monkeypatch.setattr(sentinel, "find_scenes", find)
    assert [s.id for s in probe_live.v2_passes()] == list(probe_live.V2_PASSES)


def test_a_fallback_to_the_rule_is_not_a_timing_of_the_model(monkeypatch):
    spec = json.loads(probe_live.V2.read_text("utf-8"))
    assert [c["name"] for c in spec["inputs"][:4]] == ["pre_vv", "pre_vh", "post_vv", "post_vh"]
    assert len(spec["inputs"]) == 8
    scene = probe_live.latest_passes()[0]
    result = replace(pipeline._no_data(scene, "aux_missing"), model=spec["name"], status="ok")
    monkeypatch.setattr(pipeline, "run_pass", lambda *a: result)
    row = probe_live.run_v2(scene, sentinel.load_areas()[scene.area], spec)
    assert row["scene"] == scene.id and row["total_s"] >= 0 and "flood_km2" not in row
    result = replace(result, model="change-rule-v1", status="low_confidence")
    with pytest.raises(RuntimeError, match="aux_missing"):
        probe_live.run_v2(scene, sentinel.load_areas()[scene.area], spec)
