import json
import threading
import time

import numpy as np
import pytest
import sweep
import train
from session import Session

import data

UNPACK = data.unpack  # `fake` replaces it

RUNS = """
[runs.a]
gpus = 1
[runs.b]
gpus = 1
[runs.both]
[runs.c]
gpus = 1
"""


@pytest.fixture
def fake(monkeypatch, tmp_path):
    """train.start with no training. `plan`: {run: "fail" or "late"}, anything else finishes."""
    plan, calls, unpacked = {}, [], []
    meet = threading.Barrier(2, timeout=10)  # a and b must be running at once, or this breaks

    def start(run, work, tiles, previous=None, gpu=None):
        began = time.monotonic()
        if run in ("a", "b") and not plan:
            meet.wait()
        how = plan.get(run)
        folder = work / run
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "config.json").write_text(json.dumps(train.run_config(run)), "utf-8")
        (folder / "checkpoint.pt").write_text("x")
        Session(folder, run, elapsed0=0).write(finished=how is None)
        time.sleep(0.05)
        calls.append((run, gpu, began, time.monotonic()))
        return how is None, "boom" if how == "fail" else None

    path = tmp_path / "sweep.toml"
    path.write_text(RUNS, "utf-8")
    monkeypatch.setattr(train, "SWEEP", path)
    monkeypatch.setattr(train, "start", start)
    monkeypatch.setattr(sweep, "need", lambda job: tmp_path / job)
    monkeypatch.setattr(sweep, "find", lambda job: None)
    monkeypatch.setattr(data, "unpack", lambda src, dst: unpacked.append(dst))
    return plan, calls, unpacked, path


def test_one_gpu_runs_share_the_gpus_and_two_gpu_runs_wait_for_them(fake, tmp_path):
    p = sweep.main(tmp_path / "out", gpus=2)
    assert p["finished"] and p["job"] == "sweep" and "error" not in p
    by = {run: (gpu, began, ended) for run, gpu, began, ended in fake[1]}
    assert sorted(by) == ["a", "b", "both", "c"]
    assert {by["a"][0], by["b"][0]} == {0, 1}
    assert by["a"][1] < by["b"][2] and by["b"][1] < by["a"][2]
    assert by["both"][0] is None and by["both"][1] >= max(by[r][2] for r in "abc")
    assert not list((tmp_path / "out").rglob("checkpoint.pt"))


def test_a_failing_run_does_not_stop_the_others(fake, tmp_path):
    fake[0]["a"] = "fail"
    p = sweep.main(tmp_path / "out", gpus=2)
    assert not p["finished"] and p["error"] == "a: boom"
    assert sorted(c[0] for c in fake[1]) == ["a", "b", "both", "c"]
    assert (tmp_path / "out/a/checkpoint.pt").exists()


def test_out_of_time_starts_nothing_more(fake, tmp_path):
    fake[0]["a"] = "late"
    p = sweep.main(tmp_path / "out", gpus=1)
    assert not p["finished"] and "error" not in p
    assert [c[0] for c in fake[1]] == ["a"]


def test_the_next_session_keeps_every_run_and_trains_only_the_rest(fake, tmp_path):
    fake[0]["c"] = "fail"
    one, two = tmp_path / "s1", tmp_path / "s2"
    sweep.main(one, gpus=2)
    fake[0].clear()
    fake[1].clear()
    fake[3].write_text("[runs.c]\ngpus = 1\n", "utf-8")  # a, b, both are no longer listed
    p = sweep.main(two, one, gpus=2)
    assert p["finished"] and p["session"] == 2
    assert [c[0] for c in fake[1]] == ["c"]
    for run in ("a", "b", "both"):
        assert (two / run / "progress.json").exists()


def test_with_nothing_to_do_no_tile_is_unpacked(fake, tmp_path):
    one = tmp_path / "s1"
    fake[0]["x"] = "none"  # a and b need not meet
    sweep.main(one, gpus=1)
    fake[1].clear()
    fake[2].clear()
    p = sweep.main(tmp_path / "s2", one, gpus=1)
    assert p["finished"] and not fake[1] and not fake[2]


def test_a_changed_setting_of_a_finished_run_is_an_error(fake, tmp_path):
    fake[0]["x"] = "none"
    sweep.main(tmp_path / "s1", gpus=1)
    fake[3].write_text("[runs.a]\ngpus = 1\ntiles = 5\n", "utf-8")
    with pytest.raises(ValueError, match="tiles"):
        sweep.main(tmp_path / "s2", tmp_path / "s1", gpus=1)


def test_the_layers_the_runs_need_are_unpacked_from_every_part_that_has_them(
    fake, tmp_path, monkeypatch
):
    for part, layer in (("stats_train", "stats"), ("stats_val", "stats"), ("timing", "stats"),
                        ("static_val", "static")):  # fmt: skip
        (tmp_path / f"aux_{part}" / layer).mkdir(parents=True)
    found = lambda job: tmp_path / job if (tmp_path / job).is_dir() else None  # noqa: E731
    monkeypatch.setattr(sweep, "find", found)
    seen = []
    monkeypatch.setattr(data, "unpack", lambda src, dst: seen.append((src, dst)))
    fake[0]["x"] = "none"
    fake[3].write_text('[runs.a]\ngpus = 1\naux = ["stats"]\n', "utf-8")
    sweep.main(tmp_path / "out", unpacked=tmp_path / "tiles", gpus=1)
    parts = [tmp_path / f"aux_{p}" / "stats" for p in ("stats_train", "stats_val")]
    assert seen == [(tmp_path / "data", tmp_path / "tiles"), (parts, tmp_path / "tiles/stats")]


def test_the_two_train_parts_of_a_layer_are_joined(fake, tmp_path, monkeypatch):
    tiles = data.split_tiles("train", 2)
    for i, part in enumerate(("stats_train", "stats_train_rest")):
        folder = tmp_path / f"aux_{part}" / "stats"
        folder.mkdir(parents=True)
        data.write_split("train", {tiles[i]: np.full((4, 2, 2), i + 1, "uint8")}, folder)
    found = lambda job: tmp_path / job if (tmp_path / job).is_dir() else None  # noqa: E731
    monkeypatch.setattr(sweep, "find", found)
    monkeypatch.setattr(data, "unpack", lambda src, dst: isinstance(src, list) and UNPACK(src, dst))
    fake[0]["x"] = "none"
    fake[3].write_text('[runs.a]\ngpus = 1\naux = ["stats"]\n', "utf-8")
    sweep.main(tmp_path / "out", unpacked=tmp_path / "tiles", gpus=1)
    joined = data.load_split("train", tmp_path / "tiles/stats")
    assert {n: int(a[0, 0, 0]) for n, a in joined.items()} == {tiles[0]: 1, tiles[1]: 2}


def test_the_extra_tiles_and_the_passes_are_unpacked_only_for_the_runs_that_use_them(
    fake, tmp_path, monkeypatch
):
    for part in ("stats_train", "stats_extra"):
        for layer in ("stats", "passes"):
            (tmp_path / f"aux_{part}" / layer).mkdir(parents=True)
    found = lambda job: tmp_path / job if (tmp_path / job).is_dir() else None  # noqa: E731
    monkeypatch.setattr(sweep, "find", found)
    seen = []
    monkeypatch.setattr(data, "unpack", lambda src, dst: seen.append((src, dst)))
    fake[0]["x"] = "none"
    tiles, base, extra = (tmp_path / n for n in ("tiles", "aux_stats_train", "aux_stats_extra"))
    fake[3].write_text('[runs.a]\ngpus = 1\naux = ["stats"]\nmix_pre = true\n', "utf-8")
    sweep.main(tmp_path / "one", unpacked=tiles, gpus=1)
    assert seen == [(tmp_path / "data", tiles)] + [
        ([base / layer], tiles / layer) for layer in ("passes", "stats")
    ]
    seen.clear()
    fake[3].write_text('[runs.c]\ngpus = 1\naux = ["stats"]\ntiles = 6000\n', "utf-8")
    sweep.main(tmp_path / "two", unpacked=tiles, gpus=1)
    assert seen == [
        (tmp_path / "data", tiles),
        ([tmp_path / "data_extra"], tiles),
        ([base / "stats", extra / "stats"], tiles / "stats"),
    ]
