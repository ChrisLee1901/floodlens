import json

import tune


def test_out_of_time_error_and_finish(tmp_path, monkeypatch):
    """A later session gets the counts of the one before; an error is reported, not raised."""
    state, seen = tune.tune_postprocess.STATE, []

    def run(source, work, in_time):
        seen.append((work / state).read_text("utf-8") if (work / state).exists() else None)
        (work / state).write_text(f"counts {len(seen)}", "utf-8")
        if len(seen) == 1:
            monkeypatch.setattr(tune, "LAST", -1)
            in_time()
        if len(seen) == 2:
            raise RuntimeError("control failed")

    monkeypatch.setattr(tune.tune_postprocess, "run", run)
    monkeypatch.setattr(tune, "find", lambda job: None)
    first = tune.main(tmp_path / "1", tmp_path)
    assert not first["finished"] and "error" not in first and first["session"] == 1
    second = tune.main(tmp_path / "2", tmp_path, tmp_path / "1")
    assert second["error"] == "RuntimeError: control failed" and second["session"] == 2
    third = tune.main(tmp_path / "3", tmp_path, tmp_path / "2")
    assert third["finished"] and seen == [None, "counts 1", "counts 2"]
    assert json.loads((tmp_path / "3/progress.json").read_text("utf-8"))["job"] == "tune"
