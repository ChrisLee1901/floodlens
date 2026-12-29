import json

import kaggle_run
import pytest

COMMIT = "a" * 40


class FakeKaggle:
    """Kernels live in a dict: slug -> {"states": [...], "files": {...}}."""

    def __init__(self, quota=20.0):
        self.kernels, self.pushed, self.quota, self.plan = {}, [], quota, []

    def __call__(self, *args):
        if args[0] == "config":
            return 0, "- username: someone\n"
        if args[0] == "quota":
            return 0, f"type,used,remaining,total,reset\nGPU,1h,{self.quota}h,30h,2027-01-02\n"
        verb = args[1]
        if verb == "status":
            k = self.kernels.get(args[2].split("/")[1])
            if k is None:
                return 1, "Cannot access kernel"
            state = k["states"].pop(0) if len(k["states"]) > 1 else k["states"][0]
            return 0, f'{args[2]} has status "KernelWorkerStatus.{state}"'
        if verb == "output":
            folder = kaggle_run.Path(args[args.index("-p") + 1])
            for name, text in self.kernels[args[2].split("/")[1]]["files"].items():
                (folder / name).write_text(text, "utf-8")
            return 0, ""
        if verb == "logs":
            return 0, "Traceback"
        assert verb == "push"
        folder = kaggle_run.Path(args[args.index("-p") + 1])
        meta = json.loads((folder / "kernel-metadata.json").read_text("utf-8"))
        book = json.loads((folder / meta["code_file"]).read_text("utf-8"))
        self.pushed.append((meta, book, args))
        slug = meta["id"].split("/")[1]
        states, files = self.plan.pop(0)
        self.kernels[slug] = {"states": list(states), "files": files}
        return 0, "Kernel version 3 successfully pushed.  Please check progress at ..."


def progress(job, finished, session=1, commit=COMMIT):
    body = {"job": job, "finished": finished, "session": session, "commit": commit, "epoch": 7}
    return {"progress.json": json.dumps(body)}


@pytest.fixture
def fake(monkeypatch, tmp_path):
    fake = FakeKaggle()
    monkeypatch.setattr(kaggle_run, "kaggle", fake)
    monkeypatch.setattr(kaggle_run, "pushed_commit", lambda: COMMIT)
    monkeypatch.setattr(kaggle_run.time, "sleep", lambda s: None)
    book = json.dumps({"cells": [{"source": 'COMMIT = ""'}, {"source": "code"}]})
    monkeypatch.setattr(kaggle_run, "notebook", lambda name, commit: book)
    monkeypatch.setattr(kaggle_run, "ROOT", tmp_path)
    (tmp_path / "configs").mkdir()
    return fake


def done(slug, fake, files):
    fake.kernels[slug] = {"states": ["COMPLETE"], "files": files}


def test_data_runs_on_cpu_and_brings_back_the_baseline_and_the_dev_log(fake, tmp_path):
    log = "opened_at,commit,purpose\nT1,c,build\n"
    files = progress("data", True) | {"baseline.toml": "[change_rule]\n", "dev_uses.csv": log}
    fake.plan = [(["QUEUED", "RUNNING", "COMPLETE"], files)]
    kaggle_run.run("data")
    ((meta, book, args),) = fake.pushed
    assert meta["id"] == "someone/floodlens-data"
    assert not meta["enable_gpu"] and meta["enable_internet"] and "--accelerator" not in args
    assert book["cells"][0]["source"] == f"COMMIT = {COMMIT!r}"
    assert (tmp_path / "configs/baseline.toml").read_text() == "[change_rule]\n"
    assert (tmp_path / "experiments/dev_uses.csv").read_text() == log
    # running it again finds the finished run: nothing is pushed or logged twice
    kaggle_run.run("data")
    assert len(fake.pushed) == 1
    assert (tmp_path / "experiments/dev_uses.csv").read_text() == log


def test_train_is_public_and_a_second_session_mounts_the_first(fake):
    done("floodlens-data", fake, progress("data", True))
    fake.plan = [
        (["RUNNING", "COMPLETE"], progress("train", False)),
        (["RUNNING", "COMPLETE"], progress("train", True, session=2)),
    ]
    kaggle_run.run("train")
    first, second = (p[0] for p in fake.pushed)
    assert first["enable_gpu"] and not first["is_private"]
    assert fake.pushed[0][2][-2:] == ("--accelerator", "NvidiaTeslaT4")
    assert first["kernel_sources"] == ["someone/floodlens-data"]
    assert (first["id"], second["id"]) == (
        "someone/floodlens-train-a",
        "someone/floodlens-train-b",
    )
    assert second["kernel_sources"] == ["someone/floodlens-data", "someone/floodlens-train-a"]


def test_evaluate_mounts_the_newest_finished_training(fake):
    done("floodlens-data", fake, progress("data", True))
    done("floodlens-train-a", fake, progress("train", False))
    done("floodlens-train-b", fake, progress("train", True, session=2))
    fake.plan = [(["COMPLETE"], progress("evaluate", True))]
    kaggle_run.run("evaluate")
    meta = fake.pushed[0][0]
    assert meta["kernel_sources"] == ["someone/floodlens-data", "someone/floodlens-train-b"]
    assert meta["is_private"] and not meta["enable_gpu"]


def test_nothing_is_pushed_without_quota_or_inputs(fake):
    with pytest.raises(SystemExit, match="data"):
        kaggle_run.run("train")
    done("floodlens-data", fake, progress("data", True))
    fake.quota = 0.5
    with pytest.raises(SystemExit, match="quota"):
        kaggle_run.run("train")
    assert not fake.pushed


def test_an_interrupted_script_follows_the_running_session(fake):
    done("floodlens-data", fake, progress("data", True))
    fake.kernels["floodlens-train-a"] = {
        "states": ["RUNNING", "RUNNING", "COMPLETE"],
        "files": progress("train", True),
    }
    kaggle_run.run("train")
    assert not fake.pushed


def test_an_unfinished_run_is_continued_at_its_own_commit(fake):
    done("floodlens-data", fake, progress("data", True))
    done("floodlens-train-a", fake, progress("train", False, commit="b" * 40))
    fake.plan = [(["COMPLETE"], progress("train", True, session=2, commit="b" * 40))]
    kaggle_run.run("train")
    meta, book, _ = fake.pushed[0]
    assert meta["id"].endswith("train-b") and book["cells"][0]["source"] == f"COMMIT = {'b' * 40!r}"


def test_new_code_after_a_finished_run_starts_fresh(fake):
    done("floodlens-data", fake, progress("data", True))
    done("floodlens-train-a", fake, progress("train", True, commit="b" * 40))
    fake.plan = [(["COMPLETE"], progress("train", True))]
    kaggle_run.run("train")
    meta, book, _ = fake.pushed[0]
    assert meta["kernel_sources"] == ["someone/floodlens-data"]
    assert book["cells"][0]["source"] == f"COMMIT = {COMMIT!r}"


def test_a_failed_session_stops_with_its_log(fake, tmp_path):
    fake.plan = [(["ERROR"], {"dev_uses.csv": "opened_at,commit,purpose\nT1,c,build\n"})]
    with pytest.raises(SystemExit, match="ERROR"):
        kaggle_run.run("data")
    assert (tmp_path / "runs/kaggle/data/error.log").read_text() == "Traceback"
    # the failed run had already opened vn_dev, so it still counts
    assert "T1" in (tmp_path / "experiments/dev_uses.csv").read_text()


def test_a_missing_login_stops_at_once(monkeypatch):
    monkeypatch.setattr(kaggle_run, "kaggle", lambda *a: (1, "Authentication required to call"))
    with pytest.raises(SystemExit, match="auth login"):
        kaggle_run.status("someone/floodlens-data")
