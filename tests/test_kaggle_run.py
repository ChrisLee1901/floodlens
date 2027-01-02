import json
import re

import data_aux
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
                if re.search(args[args.index("--file-pattern") + 1], name):
                    (folder / name).parent.mkdir(exist_ok=True)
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


def progress(job, finished, session=1, commit=COMMIT, at="2026-12-29T10:00:00Z", **extra):
    body = {"job": job, "finished": finished, "session": session, "commit": commit, "at": at}
    return {"progress.json": json.dumps(body | extra)}


@pytest.fixture
def fake(monkeypatch, tmp_path):
    fake = FakeKaggle()
    monkeypatch.setattr(kaggle_run, "kaggle", fake)
    monkeypatch.setattr(kaggle_run, "pushed_commit", lambda: COMMIT)
    monkeypatch.setattr(kaggle_run, "same_code", lambda name, a, b: a == b)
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


def test_the_small_files_of_each_run_are_downloaded(fake, tmp_path):
    done("floodlens-data", fake, progress("data", True))
    names = ["full/metrics.csv", "no_dry/model-fp32.onnx", "full/checkpoint.pt", "a/b/deep.json"]
    fake.plan = [(["COMPLETE"], progress("train", True) | dict.fromkeys(names, "x"))]
    kaggle_run.run("train")
    folder = tmp_path / "runs/kaggle/train-a"
    assert [(folder / n).exists() for n in names] == [True, True, False, False]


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
    fake.quota = 5.9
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
    done("floodlens-data", fake, progress("data", True, commit="b" * 40))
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


OLD, LATER = "b" * 40, "2026-12-30T10:00:00Z"


def test_evaluate_takes_the_training_of_this_code_not_the_highest_session(fake):
    done("floodlens-data", fake, progress("data", True))
    done("floodlens-train-a", fake, progress("train", True))
    done("floodlens-train-b", fake, progress("train", True, session=2, commit=OLD))
    fake.plan = [(["COMPLETE"], progress("evaluate", True))]
    kaggle_run.run("evaluate")
    assert fake.pushed[0][0]["kernel_sources"][1] == "someone/floodlens-train-a"


def test_inputs_from_other_code_need_an_explicit_commit(fake):
    done("floodlens-data", fake, progress("data", True))
    done("floodlens-train-a", fake, progress("train", True, commit=OLD))
    with pytest.raises(SystemExit, match="--input-commit bbbbbbb"):
        kaggle_run.run("evaluate")
    assert not fake.pushed
    fake.plan = [(["COMPLETE"], progress("evaluate", True))]
    kaggle_run.run("evaluate", input_commit=OLD[:7])
    assert fake.pushed[0][0]["kernel_sources"][1] == "someone/floodlens-train-a"


def test_the_latest_unfinished_run_is_found_by_time_not_session_number(fake):
    done("floodlens-data", fake, progress("data", True, commit=OLD))
    done("floodlens-train-a", fake, progress("train", False, commit=OLD, at=LATER))
    done("floodlens-train-b", fake, progress("train", True, session=2, commit="c" * 40))
    fake.plan = [(["COMPLETE"], progress("train", True, session=2, commit=OLD, at=LATER + "1"))]
    kaggle_run.run("train")
    assert fake.pushed[0][0]["kernel_sources"][-1] == "someone/floodlens-train-a"


def test_over_budget_stops_and_resumes_only_with_changed_code(fake, monkeypatch):
    fake.plan = [(["COMPLETE"], progress("train", False, commit=OLD, error="projected 9 h"))]
    fake_head = [OLD]
    monkeypatch.setattr(kaggle_run, "pushed_commit", lambda: fake_head[0])
    done("floodlens-data", fake, progress("data", True, commit=OLD))
    for _ in range(2):  # the run itself, then a rerun without any change
        with pytest.raises(SystemExit, match="projected 9 h"):
            kaggle_run.run("train")
    assert len(fake.pushed) == 1
    fake_head[0] = COMMIT
    done("floodlens-data", fake, progress("data", True))
    fake.plan = [(["COMPLETE"], progress("train", True, session=2, at=LATER))]
    kaggle_run.run("train")
    meta, book, _ = fake.pushed[1]
    assert meta["kernel_sources"][-1] == "someone/floodlens-train-a"
    assert book["cells"][0]["source"] == f"COMMIT = {COMMIT!r}"


def test_only_files_a_notebook_uses_make_its_run_old(tmp_path, monkeypatch):
    monkeypatch.setattr(kaggle_run, "ROOT", tmp_path)

    def commit(path):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(path + str(len(list(tmp_path.rglob("*")))))
        kaggle_run.git("add", ".")
        who = ("-c", "user.name=t", "-c", "user.email=t")
        kaggle_run.git(*who, "commit", "-qm", path)
        return kaggle_run.git("rev-parse", "HEAD").strip()

    kaggle_run.git("init", "-q")
    first = commit("kaggle/data.ipynb")
    docs = commit("docs/x.md")
    baseline = commit("configs/baseline.toml")
    assert kaggle_run.same_code("data", first, docs)
    assert kaggle_run.same_code("train", first, baseline)
    assert not kaggle_run.same_code("evaluate", first, baseline)
    trained = commit("kaggle/src/train.py")
    assert kaggle_run.same_code("data", first, trained)
    assert not kaggle_run.same_code("train", first, trained)
    for path in ("configs/train.toml", "kaggle/src/export.py"):
        before, after = trained, commit(path)
        assert kaggle_run.same_code("data", before, after)
        assert not kaggle_run.same_code("train", before, after)
        assert not kaggle_run.same_code("evaluate", before, after)
        trained = after
    assert not kaggle_run.same_code("data", "f" * 40, first)  # unknown commit
    locked = commit("data/dry_passes.csv")
    assert not kaggle_run.same_code("data", trained, locked)


def test_diagnose_is_a_private_cpu_notebook_on_the_pinned_inputs(fake):
    done("floodlens-data", fake, progress("data", True, commit=kaggle_run.PINNED["data"]))
    done("floodlens-train-a", fake, progress("train", True, commit=kaggle_run.PINNED["train"]))
    fake.quota = 0.0  # CPU: no GPU quota needed
    fake.plan = [(["COMPLETE"], progress("diagnose", True))]
    kaggle_run.main(["diagnose"])
    ((meta, _, args),) = fake.pushed
    assert meta["id"] == "someone/floodlens-diagnose"
    assert meta["is_private"] and not meta["enable_gpu"] and "--accelerator" not in args
    assert meta["kernel_sources"] == ["someone/floodlens-data", "someone/floodlens-train-a"]


def test_the_listed_files_exist():
    for paths in kaggle_run.USES.values():
        for path in paths:
            assert kaggle_run.Path(path).exists(), path


def test_following_a_session_does_not_start_another_when_the_code_has_moved_on(fake):
    fake.kernels["floodlens-train-a"] = {
        "states": ["RUNNING", "COMPLETE"],
        "files": progress("train", True, commit=OLD),
    }
    kaggle_run.run("train")
    assert not fake.pushed


def test_a_run_without_progress_is_not_repeated(fake):
    fake.plan = [(["COMPLETE"], {})]
    with pytest.raises(SystemExit, match="progress.json"):
        kaggle_run.run("data")
    assert len(fake.pushed) == 1


def test_input_commit_applies_only_to_the_input_that_needs_it(fake):
    # data rebuilt with the current code, training from before the change
    done("floodlens-data", fake, progress("data", True))
    done("floodlens-train-a", fake, progress("train", True, commit=OLD))
    fake.plan = [(["COMPLETE"], progress("evaluate", True))]
    kaggle_run.run("evaluate", input_commit=OLD[:7])
    meta, book, _ = fake.pushed[0]
    assert meta["kernel_sources"] == ["someone/floodlens-data", "someone/floodlens-train-a"]
    assert book["cells"][0]["source"] == f"COMMIT = {COMMIT!r}"


def test_an_unfinished_data_build_goes_on_in_the_second_notebook(fake, tmp_path):
    files = progress("data", True, session=2, at=LATER) | {"baseline.toml": "[change_rule]\n"}
    fake.plan = [(["COMPLETE"], progress("data", False)), (["COMPLETE"], files)]
    kaggle_run.run("data")
    first, second = (p[0] for p in fake.pushed)
    assert (first["id"], second["id"]) == ("someone/floodlens-data", "someone/floodlens-data-b")
    assert second["kernel_sources"] == ["someone/floodlens-data"] and not second["enable_gpu"]
    assert (tmp_path / "configs/baseline.toml").exists()
    fake.plan = [(["COMPLETE"], progress("train", True))]
    kaggle_run.run("train")
    assert fake.pushed[2][0]["kernel_sources"] == ["someone/floodlens-data-b"]


SWEEP_AUX = ["someone/floodlens-aux-stats-train", "someone/floodlens-aux-stats-val-b"]
REST = [n for n in kaggle_run.INPUTS["sweep"] if n in kaggle_run.REST_PARTS]  # the pinned ones
SWEEP_AUX += [f"someone/floodlens-{kaggle_run.SLOTS[n][0]}" for n in REST]


def sweep_inputs(fake):
    """What a sweep mounts. The first slot of stats_val ran out of time, the second finished."""
    done("floodlens-data", fake, progress("data", True))
    slots = ["aux-stats-train", "aux-stats-val", "aux-stats-val-b"]
    for slot in [*slots, *(kaggle_run.SLOTS[n][0] for n in REST)]:
        job = slot.removesuffix("-b").replace("-", "_")
        commit = kaggle_run.PINNED[job] + "0" * 33
        files = progress(job, slot != "aux-stats-val", commit=commit)
        done(f"floodlens-{slot}", fake, files | {"stats/train.npz": "tiles"})


def test_sweep_is_public_on_the_gpu_mounts_data_and_layers_and_alternates(fake, tmp_path):
    sweep_inputs(fake)
    fake.plan = [
        (["COMPLETE"], progress("sweep", False)),
        (["COMPLETE"], progress("sweep", True, session=2, at=LATER)),
    ]
    kaggle_run.run("sweep")
    first, second = (p[0] for p in fake.pushed)
    assert first["enable_gpu"] and not first["is_private"]
    assert fake.pushed[0][2][-2:] == ("--accelerator", "NvidiaTeslaT4")
    sources = ["someone/floodlens-data", *SWEEP_AUX]
    assert first["kernel_sources"] == sources
    assert [p["id"].split("/floodlens-")[1] for p in (first, second)] == ["sweep-a", "sweep-b"]
    assert second["kernel_sources"] == [*sources, "someone/floodlens-sweep-a"]
    assert not list(tmp_path.rglob("*.npz"))  # the layers stay on Kaggle


def test_new_code_after_a_finished_sweep_goes_on_from_it(fake):
    sweep_inputs(fake)
    done("floodlens-sweep-a", fake, progress("sweep", True, commit=OLD))
    fake.plan = [(["COMPLETE"], progress("sweep", True, session=2, at=LATER))]
    kaggle_run.run("sweep")
    meta, book, _ = fake.pushed[0]
    assert meta["id"].endswith("sweep-b")
    assert meta["kernel_sources"][-1] == "someone/floodlens-sweep-a"
    assert book["cells"][0]["source"] == f"COMMIT = {COMMIT!r}"


def test_the_pinned_data_and_training_are_found_although_the_code_differs(fake):
    pins = kaggle_run.PINNED
    done("floodlens-data", fake, progress("data", True, commit=pins["data"] + "0" * 33))
    done("floodlens-train-a", fake, progress("train", True, commit=pins["train"] + "0" * 33))
    fake.plan = [(["COMPLETE"], progress("evaluate", True))]
    kaggle_run.run("evaluate")
    sources = fake.pushed[0][0]["kernel_sources"]
    assert sources == ["someone/floodlens-data", "someone/floodlens-train-a"]


def test_a_shorter_session_may_ask_for_less_quota(fake):
    sweep_inputs(fake)
    fake.quota = 2.5
    with pytest.raises(SystemExit, match="quota"):
        kaggle_run.run("sweep")
    fake.plan = [(["COMPLETE"], progress("sweep", True))]
    kaggle_run.run("sweep", gpu_hours=2)
    assert len(fake.pushed) == 1


@pytest.mark.parametrize("name", list(kaggle_run.PINNED))
def test_the_command_line_cannot_overwrite_a_pinned_run(fake, capsys, name):
    with pytest.raises(SystemExit) as stopped:
        kaggle_run.main([name])  # in process: `kaggle` is the fake, nothing can be pushed
    assert stopped.value.code == 2 and "invalid choice" in capsys.readouterr().err
    assert not fake.pushed


def test_a_missing_pinned_run_is_not_to_be_built_again(fake):
    with pytest.raises(SystemExit, match="pinned 'data' run .* is missing") as stopped:
        kaggle_run.run("sweep")
    assert "kaggle_run.py" not in str(stopped.value) and not fake.pushed


def test_the_files_of_a_run_with_an_underscore_are_downloaded():
    assert re.search(kaggle_run.WANTED, "m0_750/val_per_tile.json")


def test_every_aux_part_has_its_own_slots_and_pushes_data_aux(fake):
    assert kaggle_run.AUX == tuple(data_aux.PARTS)
    slots = [s for p in kaggle_run.AUX for s in kaggle_run.SLOTS[f"aux_{p}"]]
    assert len(set(slots)) == 2 * len(kaggle_run.AUX)
    for slot, job in (("data", "data"), ("data-extra", "data_extra")):
        done(f"floodlens-{slot}", fake, progress(job, True))
    fake.quota = 0.0  # CPU
    for part in kaggle_run.AUX:
        fake.plan = [(["COMPLETE"], progress(f"aux_{part}", True))]
        kaggle_run.run(f"aux_{part}")  # a pinned part is no longer a command
        meta, book, args = fake.pushed[-1]
        assert meta["id"] == f"someone/floodlens-aux-{part.replace('_', '-')}"
        assert meta["code_file"] == "data_aux.ipynb" and meta["is_private"]
        assert not meta["enable_gpu"] and "--accelerator" not in args
        tiles = "data-extra" if part == "stats_extra" else "data"
        assert meta["kernel_sources"] == [f"someone/floodlens-{tiles}"]
        cell = book["cells"][0]["source"]
        assert cell.startswith(f"COMMIT = {COMMIT!r}\n")
        scope: dict = {}
        with pytest.MonkeyPatch.context() as m:
            m.setenv("FLOODLENS_PART", "")
            exec(cell, scope)
            assert scope["os"].environ["FLOODLENS_PART"] == part


def test_the_extra_tiles_are_a_cpu_build_of_data_ipynb_and_data_stays_as_it_is(
    fake, tmp_path, monkeypatch
):
    monkeypatch.delitem(kaggle_run.PINNED, "data_extra")  # a pinned name is not a command
    fake.quota = 0.0  # CPU
    fake.plan = [
        (["COMPLETE"], progress("data_extra", False)),
        (["COMPLETE"], progress("data_extra", True, session=2, at=LATER)),
    ]
    kaggle_run.main(["data_extra"])
    (one, book, args), (two, _, _) = fake.pushed
    assert [m["id"] for m in (one, two)] == [f"someone/floodlens-data-extra{s}" for s in ("", "-b")]
    assert one["code_file"] == "data.ipynb" and one["is_private"] and not one["enable_gpu"]
    assert "--accelerator" not in args
    assert one["kernel_sources"] == [] and two["kernel_sources"] == [one["id"]]
    assert book["cells"][0]["source"].endswith("os.environ['FLOODLENS_PART'] = 'extra'")
    assert not (tmp_path / "configs/baseline.toml").exists()  # only `data` writes it


def test_a_rest_part_is_mounted_by_the_sweep_only_once_it_is_pinned():
    """Until then listing it would stop every sweep, whatever it trains."""
    assert set(kaggle_run.REST_PARTS) <= {"data_extra", *(f"aux_{p}" for p in kaggle_run.AUX)}
    assert REST == [n for n in kaggle_run.REST_PARTS if n in kaggle_run.PINNED]


def test_probe_is_a_private_cpu_notebook_on_the_pinned_models(fake, tmp_path):
    pins = kaggle_run.PINNED_FOR["probe"]
    done("floodlens-evaluate", fake, progress("evaluate", True, commit=pins["evaluate"] + "0" * 33))
    done("floodlens-sweep-a", fake, progress("sweep", True, commit=pins["sweep"] + "0" * 33))
    (tmp_path / "experiments").mkdir()
    fake.quota = 0.0  # CPU
    fake.plan = [(["COMPLETE"], progress("probe", True) | {"dry_fp.json": "{}"})]
    kaggle_run.main(["probe"])
    ((meta, _, args),) = fake.pushed
    assert meta["id"] == "someone/floodlens-probe" and meta["code_file"] == "probe.ipynb"
    assert meta["is_private"] and not meta["enable_gpu"] and "--accelerator" not in args
    assert meta["kernel_sources"] == ["someone/floodlens-evaluate", "someone/floodlens-sweep-a"]
    assert (tmp_path / "experiments/dry_fp-i1_full.json").read_text() == "{}"


def test_int8_gap_is_a_private_cpu_notebook_on_the_screening_run(fake, tmp_path):
    inputs = kaggle_run.INPUTS["int8_gap"]
    for name in inputs[:-1]:
        commit = kaggle_run.PINNED[name] + "0" * 33
        done(f"floodlens-{kaggle_run.SLOTS[name][0]}", fake, progress(name, True, commit=commit))
    # both sweep slots are finished: the one with a1_screen is mounted, whichever it is
    for slot, commit in (("a", "02389dc"), ("b", kaggle_run.PINNED_FOR["int8_gap"]["sweep"])):
        p = progress("sweep", True, commit=commit + "0" * 33)
        done(f"floodlens-sweep-{slot}", fake, p)
    (tmp_path / "experiments").mkdir()
    fake.quota = 0.0  # CPU
    fake.plan = [(["COMPLETE"], progress("int8_gap", True) | {"int8_gap.json": "{}"})]
    kaggle_run.main(["int8_gap"])
    ((meta, _, args),) = fake.pushed
    assert meta["id"] == "someone/floodlens-int8-gap" and meta["code_file"] == "int8_gap.ipynb"
    assert meta["is_private"] and not meta["enable_gpu"] and "--accelerator" not in args
    assert meta["kernel_sources"] == [
        f"someone/floodlens-{s}" for s in ("data", "aux-stats-train", "aux-stats-val")
    ] + ["someone/floodlens-aux-stats-train-rest", "someone/floodlens-sweep-b"]
    assert (tmp_path / "experiments/int8_gap-a1_screen.json").read_text() == "{}"


def test_infer_v2_mounts_the_pinned_runs_and_goes_on_in_its_second_notebook(fake, tmp_path):
    for name in kaggle_run.INPUTS["infer_v2"][:4]:
        commit = kaggle_run.PINNED[name] + "0" * 33
        done(f"floodlens-{kaggle_run.SLOTS[name][0]}", fake, progress(name, True, commit=commit))
    pins = kaggle_run.PINNED_FOR["infer_v2"]
    assert pins == {"sweep": "aa5ab14", "diagnose": "40dfedd"}
    for slot, commit in (("a", "5583cee"), ("b", pins["sweep"])):
        p = progress("sweep", True, commit=commit + "0" * 33)
        done(f"floodlens-sweep-{slot}", fake, p)
    p = progress("diagnose", True, commit=pins["diagnose"] + "0" * 33)
    done("floodlens-diagnose", fake, p)
    (tmp_path / "experiments").mkdir()
    fake.quota = 0.0  # CPU
    end = progress("infer_v2", True, session=2, at=LATER) | {"infer_v2.json": "{}"}
    fake.plan = [(["COMPLETE"], progress("infer_v2", False)), (["COMPLETE"], end)]
    kaggle_run.main(["infer_v2"])
    (one, _, args), (two, _, _) = fake.pushed
    assert [m["id"] for m in (one, two)] == [f"someone/floodlens-infer-v2{s}" for s in ("", "-b")]
    assert one["is_private"] and not one["enable_gpu"] and "--accelerator" not in args
    slugs = ("data", "aux-stats-train", "aux-stats-val", "aux-stats-train-rest", "sweep-b")
    assert one["kernel_sources"] == [f"someone/floodlens-{s}" for s in (*slugs, "diagnose")]
    assert two["kernel_sources"] == [*one["kernel_sources"], one["id"]]
    files = [p.name for p in (tmp_path / "experiments").iterdir()]
    assert files == ["infer_v2-i1_full.json"]  # no earlier result is touched


def test_tune_is_a_private_cpu_notebook_on_the_pinned_probabilities(fake, tmp_path):
    pin = kaggle_run.PINNED_FOR["tune"]["infer_v2"]
    assert pin == "4d410b4"
    p = progress("infer_v2", True, commit=pin + "0" * 33)
    done("floodlens-infer-v2", fake, p)
    (tmp_path / "experiments").mkdir()
    fake.quota = 0.0  # CPU
    end = progress("tune", True, session=2, at=LATER) | {"tune.json": "{}"}
    fake.plan = [(["COMPLETE"], progress("tune", False)), (["COMPLETE"], end)]
    kaggle_run.main(["tune"])
    (one, _, args), (two, _, _) = fake.pushed
    assert [m["id"] for m in (one, two)] == ["someone/floodlens-tune", "someone/floodlens-tune-b"]
    assert one["is_private"] and not one["enable_gpu"] and "--accelerator" not in args
    assert one["kernel_sources"] == ["someone/floodlens-infer-v2"]
    assert two["kernel_sources"] == ["someone/floodlens-infer-v2", "someone/floodlens-tune"]
    assert (tmp_path / "experiments/tune-i1_full.json").read_text() == "{}"


def test_evaluate_v2_mounts_the_pinned_models_and_keeps_every_dev_opening(fake, tmp_path):
    pins = kaggle_run.PINNED_FOR["evaluate_v2"]
    assert pins == {"evaluate": "3e177fb", "sweep": "aa5ab14", "infer_v2": "4d410b4"}
    sources = {"data": "data", "evaluate": "evaluate", "sweep": "sweep-b", "infer_v2": "infer-v2"}
    for name, slot in sources.items():
        commit = (pins | kaggle_run.PINNED)[name] + "0" * 33
        done(f"floodlens-{slot}", fake, progress(name, True, commit=commit))
    (tmp_path / "experiments").mkdir()
    fake.quota = 0.0  # CPU
    log = "opened_at,commit,purpose\nT1,c,look\n"
    first = progress("evaluate_v2", False) | {"dev_uses.csv": log}
    end = progress("evaluate_v2", True, session=2, at=LATER) | {"dev_uses.csv": log + "T2,c,look\n"}
    end |= {"evaluate_v2.json": "{}", "per_tile.json": "[]"}
    fake.plan = [(["COMPLETE"], first), (["COMPLETE"], end)]
    kaggle_run.main(["evaluate_v2"])
    (one, _, args), (two, _, _) = fake.pushed
    assert [m["id"] for m in (one, two)] == [
        f"someone/floodlens-evaluate-v2{s}" for s in ("", "-b")
    ]
    assert one["code_file"] == "evaluate_v2.ipynb" and one["is_private"]
    assert not one["enable_gpu"] and "--accelerator" not in args
    assert one["kernel_sources"] == [f"someone/floodlens-{s}" for s in sources.values()]
    assert two["kernel_sources"] == [*one["kernel_sources"], one["id"]]
    experiments = tmp_path / "experiments"
    assert (experiments / "evaluate_v2-i1_full.json").read_text() == "{}"
    assert (experiments / "evaluate_v2-i1_full-per_tile.json").read_text() == "[]"
    assert (experiments / "dev_uses.csv").read_text() == log + "T2,c,look\n"


def test_evaluate_v2_with_a_result_is_never_pushed_again(fake, tmp_path):
    (tmp_path / "experiments").mkdir()
    files = progress("evaluate_v2", True, commit="b" * 40)  # other code, never brought home
    done("floodlens-evaluate-v2", fake, files | {"evaluate_v2.json": "{}", "per_tile.json": "[]"})
    kaggle_run.main(["evaluate_v2"])
    assert (tmp_path / "experiments/evaluate_v2-i1_full.json").read_text() == "{}"
    fake.kernels.clear()
    with pytest.raises(SystemExit, match="not opened again"):
        kaggle_run.main(["evaluate_v2"])
    assert fake.pushed == []
