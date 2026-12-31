import json

import probe
import pytest


@pytest.mark.parametrize(("got", "ok"), [(105387 / 19464467, True), (105389 / 19464467, False)])
def test_all_models_are_scored_and_a_wrong_control_is_an_error(tmp_path, monkeypatch, got, ok):
    asked = {}

    def fake(paths):
        asked.update(paths)
        return {"pooled": {"all": {"v1": {"dry_fp_raw": got}}}}

    monkeypatch.setattr(probe.probe_rice, "probe", fake)
    ev, sw, work = tmp_path / "evaluate", tmp_path / "sweep", tmp_path / "work"
    result = probe.main(work, ev, sw)
    assert asked == {
        "v1": ev / "model-fp32.onnx",
        "i1_full": sw / "i1_full" / "model-fp32.onnx",
        "i2_full": sw / "i2_full" / "model-fp32.onnx",
    }
    assert result["control"] == {"expected": 0.0054143, "got": got, "ok": ok}
    assert json.loads((work / "dry_fp.json").read_text("utf-8")) == result
    progress = json.loads((work / "progress.json").read_text("utf-8"))
    assert progress["job"] == "probe" and progress["finished"] is ok
    assert ("error" in progress) is not ok
