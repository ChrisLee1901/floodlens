import hashlib
import json

import probe_live
import pytest

from floodlens import context, sentinel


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


def test_a_failing_area_is_recorded_and_the_others_still_run(monkeypatch, tmp_path):
    def run_area(scene, area, model, cfg):
        if scene.area == "hue":
            raise sentinel.ReadFailed("read_failed: timeout")
        return {"total_s": 1.0}

    monkeypatch.setattr(probe_live, "run_area", run_area)
    out = tmp_path / "timing.json"
    assert probe_live.run_all(None, {}, out) is False
    result = json.loads(out.read_text("utf-8"))
    assert result["ok"] is False
    assert "timeout" in result["areas"]["hue"]["error"]
    assert result["areas"]["le-thuy"] == {"total_s": 1.0}
    assert len(result["areas"]) == 4
