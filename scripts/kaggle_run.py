"""Run a notebook on Kaggle until it is finished: python scripts/kaggle_run.py <notebook>

A run counts as current while the files it uses (USES) are unchanged. To feed a notebook from an
older run on purpose, add: --input-commit <sha of that run>

Checks the quota, pushes kaggle/<name>.ipynb at the current public commit, waits, and downloads
the small results to runs/kaggle/<name>/. A data build or a sweep that is not finished goes on in
a second notebook (data and data-b, sweep-a and sweep-b), each mounting the other's output. All
state is on Kaggle, so running this again follows the session in progress.
"""

import argparse
import json
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POLL = 60
MAX_SESSIONS = 4
# GPU hours left before a training session may start: all three runs should fit, a session cut off
# by the quota can lose its output
MIN_QUOTA = 6.0
SLOTS = {"data": ["data", "data-b"], "train": ["train-a", "train-b"], "evaluate": ["evaluate"]}
SLOTS |= {"sweep": ["sweep-a", "sweep-b"], "diagnose": ["diagnose"], "probe": ["probe"]}
SLOTS |= {"int8_gap": ["int8-gap"], "data_extra": ["data-extra", "data-extra-b"]}
SLOTS |= {"infer_v2": ["infer-v2", "infer-v2-b"], "tune": ["tune", "tune-b"]}
SLOTS |= {"evaluate_v2": ["evaluate-v2", "evaluate-v2-b"]}
INPUTS = {"data": [], "data_extra": [], "train": ["data"], "evaluate": ["data", "train"]}
INPUTS |= {"diagnose": ["data", "train"], "probe": ["evaluate", "sweep"]}
INPUTS |= {
    "int8_gap": ["data", "aux_stats_train", "aux_stats_val", "aux_stats_train_rest", "sweep"]
}
INPUTS |= {"infer_v2": [*INPUTS["int8_gap"], "diagnose"], "tune": ["infer_v2"]}
INPUTS |= {"evaluate_v2": ["data", "evaluate", "sweep", "infer_v2"]}
# = data_aux.PARTS, a test compares them
AUX = ("timing", "stats_train", "stats_val", "static_train", "static_val")
AUX += ("optical_train", "optical_val", "stats_train_rest", "static_train_rest", "stats_extra")
GPU = ("train", "sweep")
KEPT = ("sweep",)  # a session always goes on from the last one, which holds every earlier run
# what Phase 2B builds on, whatever code has changed since: the tiles and v1 must not move
PINNED = {"data": "ad59e25", "train": "b5b2003"}
PINNED |= {"aux_stats_train": "18c1031", "aux_stats_val": "18c1031"}
PINNED |= {"aux_static_train": "43bf090", "aux_static_val": "43bf090"}
PINNED |= {"aux_stats_train_rest": "29fcea1", "aux_static_train_rest": "a7751b9"}
PINNED |= {"aux_optical_train": "06272a8", "aux_optical_val": "06272a8"}
PINNED |= {"data_extra": "8389861", "aux_stats_extra": "3e30ba2"}
# the runs holding the models a notebook scores; their names stay commands, unlike PINNED's
PINNED_FOR = {"probe": {"evaluate": "3e177fb", "sweep": "02389dc"}}
PINNED_FOR |= {"int8_gap": {"sweep": "4937156"}}  # a1_screen
PINNED_FOR |= {"infer_v2": {"sweep": "aa5ab14", "diagnose": "40dfedd"}}  # i1_full; val's layers
PINNED_FOR |= {"tune": {"infer_v2": "4d410b4"}}  # the probabilities of the INT8 that ships
# v1 INT8, v2 FP32, v2 INT8: the files whose SHA-256 the notebook checks
PINNED_FOR |= {"evaluate_v2": {"evaluate": "3e177fb", "sweep": "aa5ab14", "infer_v2": "4d410b4"}}
# the statistics of the sweep's runs (I2-I4 are dropped, their layers no longer mounted) and the
# tiles of E1. These are mounted once they are pinned: before that, listing them would stop every
# sweep with "no finished run"
REST_PARTS = ("aux_stats_train_rest", "data_extra", "aux_stats_extra")
INPUTS["sweep"] = ["data", "aux_stats_train", "aux_stats_val"]
INPUTS["sweep"] += [p for p in REST_PARTS if p in PINNED]
_ALWAYS = ["pyproject.toml", "data/splits.csv", "kaggle/src/session.py", "kaggle/src/data.py"]
_ALWAYS += ["data/splits_extra.csv"]
_ALWAYS += [f"src/floodlens/{m}.py" for m in ("types", "preprocess", "metrics", "baselines")]
_ALWAYS += ["src/floodlens/sentinel.py", "scripts/fetch_gfm.py"]
_ALWAYS += ["src/floodlens/dry.py", "src/floodlens/context.py"]  # dry_train
_ALWAYS += ["data/dry_passes.csv", "configs/areas.toml"]
_TRAIN = [f"src/floodlens/{m}.py" for m in ("infer", "postprocess")]
_TRAIN += ["kaggle/src/train.py", "kaggle/src/export.py"]
_TRAIN += ["kaggle/src/models.py"]
_TRAIN += ["configs/train.toml", "configs/inputs.toml", "configs/postprocess.toml"]
# the files whose change makes a notebook's finished run old; the notebooks contain the setup cell
USES = {
    "data": [*_ALWAYS, "kaggle/data.ipynb"],
    "data_extra": [*_ALWAYS, "kaggle/data.ipynb"],
    "train": [*_ALWAYS, *_TRAIN, "kaggle/train.ipynb"],
    "evaluate": [*_ALWAYS, *_TRAIN, "kaggle/evaluate.ipynb", "configs/baseline.toml"],
    "sweep": [*_ALWAYS, *_TRAIN, "kaggle/src/sweep.py", "configs/sweep.toml", "kaggle/sweep.ipynb"]
    + ["src/floodlens/aux_layers.py", "kaggle/src/data_aux.py"],
    "diagnose": [*_ALWAYS, *_TRAIN, "kaggle/src/diagnose.py", "kaggle/diagnose.ipynb"],
    "probe": [*_ALWAYS, *_TRAIN, "kaggle/src/probe.py", "kaggle/probe.ipynb"]
    + ["scripts/probe_rice.py", "src/floodlens/aux_layers.py", "src/floodlens/pipeline.py"]
    + ["configs/baseline.toml", "src/floodlens/production.py", "models/production.json"],
    "int8_gap": [*_ALWAYS, *_TRAIN, "kaggle/src/int8_gap.py", "kaggle/int8_gap.ipynb"]
    + ["kaggle/src/evaluate.py"],
}
USES["infer_v2"] = [*USES["int8_gap"], *USES["probe"], "kaggle/src/diagnose.py"]
USES["infer_v2"] += ["kaggle/src/infer_v2.py", "kaggle/infer_v2.ipynb", "configs/prebuilt.toml"]
USES["infer_v2"] += ["experiments/dry_fp-i1_full.json"]  # its control
USES["tune"] = [*USES["probe"], "scripts/tune_postprocess.py", "src/floodlens/experiments.py"]
USES["tune"] += ["kaggle/src/tune.py", "kaggle/tune.ipynb"]
USES["evaluate_v2"] = [*USES["infer_v2"], "src/floodlens/experiments.py", "kaggle/src/data_aux.py"]
USES["evaluate_v2"] += ["kaggle/src/evaluate_v2.py", "kaggle/evaluate_v2.ipynb"]
USES["evaluate_v2"] += [f"experiments/{f}-i1_full.json" for f in ("infer_v2", "tune")]
USES["evaluate_v2"] += [f"experiments/eval-v1/{f}.json" for f in ("evaluation", "val_per_tile")]
for _part in AUX:  # one notebook file, data_aux, in two slots per part
    _slug = f"aux-{_part.replace('_', '-')}"
    SLOTS[f"aux_{_part}"], INPUTS[f"aux_{_part}"] = [_slug, f"{_slug}-b"], ["data"]
    USES[f"aux_{_part}"] = [*_ALWAYS, "src/floodlens/aux_layers.py", "kaggle/src/data_aux.py"]
    USES[f"aux_{_part}"] += ["kaggle/data_aux.ipynb"]
INPUTS["aux_stats_extra"] = ["data_extra"]
ACTIVE = ("QUEUED", "RUNNING", "NEW_SCRIPT", "CANCEL_REQUESTED")
# everything but the tiles and the checkpoints, which stay on Kaggle; a training has folders
WANTED = r"^(\w+/)?[^/]*\.(json|csv|toml|png|onnx|bin)$"


def kaggle(*args: str) -> tuple[int, str]:
    cmd = ["uvx", "kaggle", *args]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.returncode, r.stdout + r.stderr


def must(*args: str) -> str:
    code, out = kaggle(*args)
    if code:
        raise SystemExit(f"kaggle {' '.join(args)}: {out}")
    return out


def git(*args: str) -> str:
    cmd = ["git", *args]
    return subprocess.run(
        cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True
    ).stdout


def pushed_commit() -> str:
    """HEAD, if the notebook can fetch it from GitHub and it holds all local changes."""
    if dirty := git("status", "--porcelain", "--", "kaggle", "src", "scripts", "configs", "data"):
        raise SystemExit(f"commit these first, nothing pushed:\n{dirty}")
    git("fetch", "-q", "origin")
    commit = git("rev-parse", "HEAD").strip()
    if not git("branch", "-r", "--contains", commit).strip():
        raise SystemExit(f"{commit[:7]} is not on GitHub: git push first")
    return commit


def same_code(name: str, a: str, b: str) -> bool:
    """Do two commits hold the same files for this notebook? An unknown commit does not."""
    cmd = ["git", "diff", "--quiet", a, b, "--", *USES[name]]
    return a == b or subprocess.run(cmd, cwd=ROOT, capture_output=True).returncode == 0


def newest(runs: dict[str, dict]) -> str | None:
    return max(runs, key=lambda s: (runs[s]["at"], runs[s]["session"]), default=None)


def notebook(name: str, commit: str) -> str:
    return git("show", f"{commit}:kaggle/{name}.ipynb")


def status(kernel: str, tries: int = 10) -> str | None:
    """COMPLETE, RUNNING, ERROR...; None when the notebook does not exist yet."""
    out = ""
    for _ in range(tries):
        code, out = kaggle("kernels", "status", kernel)
        if found := re.search(r'has status "(?:\w+\.)?(\w+)"', out):
            return found[1].upper()
        if code and "Cannot access kernel" in out:
            return None
        if "Authentication required" in out:
            raise SystemExit("not logged in to Kaggle: uvx kaggle auth login")
        time.sleep(POLL)
    raise SystemExit(f"no status for {kernel}: {out}")  # never guess: a wrong guess pushes twice


def keep_dev_log(folder: Path) -> None:
    """Add the notebook's vn_dev openings to experiments/dev_uses.csv, each once."""
    if not (folder / "dev_uses.csv").exists():
        return
    header, *rows = (folder / "dev_uses.csv").read_text("utf-8").splitlines()
    target = ROOT / "experiments" / "dev_uses.csv"
    target.parent.mkdir(exist_ok=True)
    have = target.read_text("utf-8").splitlines() if target.exists() else [header]
    have += [r for r in rows if r not in have]
    target.write_text("\n".join(have) + "\n", "utf-8", newline="\n")


def fetch(kernel: str, slot: str) -> dict | None:
    """Download the results; returns progress.json, or None if the run left none."""
    folder = ROOT / "runs" / "kaggle" / slot
    with tempfile.TemporaryDirectory() as tmp:
        must("kernels", "output", kernel, "-p", tmp, "-o", "-q", "--file-pattern", WANTED)
        shutil.rmtree(folder, ignore_errors=True)
        shutil.copytree(tmp, folder)
    keep_dev_log(folder)
    path = folder / "progress.json"
    return json.loads(path.read_text("utf-8")) if path.exists() else None


def finished_input(owner: str, name: str, commit: str, input_commit: str | None) -> str:
    """The kernel with an earlier notebook's finished run of this code, of `input_commit` or of
    the pinned commit.
    """
    found, others = {}, []
    wanted = tuple(c for c in (input_commit, PINNED.get(name)) if c)
    for slot in SLOTS[name]:
        kernel = f"{owner}/floodlens-{slot}"
        if status(kernel) == "COMPLETE" and (p := fetch(kernel, slot)) and p["finished"]:
            if p["commit"].startswith(wanted):
                return kernel
            if same_code(name, p["commit"], commit):
                found[kernel] = p
            else:
                others.append(p["commit"][:7])
    if kernel := newest(found):
        return kernel
    hint = f"; to use an older one add --input-commit {' or '.join(others)}" if others else ""
    if name in PINNED:  # building it again would overwrite it
        raise SystemExit(f"the pinned '{name}' run ({PINNED[name]}) is missing on Kaggle{hint}")
    raise SystemExit(
        f"no finished '{name}' run of this code: python scripts/kaggle_run.py {name}{hint}"
    )


def check_quota(hours: float = MIN_QUOTA) -> None:
    out = must("quota", "-v")
    found = re.search(r"^GPU,[^,]*,([\d.]+)h,[^,]*,(\S+)", out, re.M)
    if not found:
        raise SystemExit(f"cannot read the GPU quota, nothing pushed: {out}")
    print(f"GPU quota left: {found[1]} h", flush=True)
    if float(found[1]) < hours:
        raise SystemExit(f"GPU quota too low, need {hours} h. Try again after {found[2]}")


def push(name: str, slot: str, owner: str, sources: list[str], commit: str) -> None:
    gpu = name in GPU
    file = "data_aux" if name.startswith("aux_") else name.removesuffix("_extra")
    meta = {
        "id": f"{owner}/floodlens-{slot}",
        "title": f"floodlens {slot.replace('-', ' ')}",
        "code_file": f"{file}.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": not gpu,  # the training log and curves are public
        "enable_gpu": gpu,
        "enable_internet": True,
        "kernel_sources": sources,
    }
    book = json.loads(notebook(file, commit))
    (cell,) = [c for c in book["cells"] if c["source"].startswith("COMMIT = ")]
    cell["source"] = f"COMMIT = {commit!r}"
    if name != file:  # set here, so that the other notebooks stay as they are
        part = name.removeprefix("aux_").removeprefix("data_")
        cell["source"] += f"\nimport os\n\nos.environ['FLOODLENS_PART'] = {part!r}"
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / f"{file}.ipynb").write_text(json.dumps(book, ensure_ascii=False), "utf-8")
        (Path(tmp) / "kernel-metadata.json").write_text(json.dumps(meta), "utf-8")
        accelerator = ["--accelerator", "NvidiaTeslaT4"] if gpu else []
        out = must("kernels", "push", "-p", tmp, *accelerator)
    print(out.strip(), flush=True)
    if "successfully pushed" not in out or "not valid" in out:
        raise SystemExit(f"push failed or lost an input: {out}")


def run(name: str, input_commit: str | None = None, gpu_hours: float = MIN_QUOTA) -> None:
    if name == "evaluate_v2" and (ROOT / "experiments" / "evaluate_v2-i1_full.json").exists():
        raise SystemExit("v2 has its score on vn_dev (ADR 0017): it is not opened again")
    owner = must("config", "view")
    owner = re.search(r"username: (\S+)", owner)[1]  # pyright: ignore[reportOptionalSubscript]
    kernels = {slot: f"{owner}/floodlens-{slot}" for slot in SLOTS[name]}
    states = {slot: status(k) for slot, k in kernels.items()}
    current = next((s for s, state in states.items() if state in ACTIVE), None)
    commit = None
    for _ in range(MAX_SESSIONS + 1):
        if current is None:
            done = {s: fetch(kernels[s], s) for s, x in states.items() if x == "COMPLETE"}
            ends = {s: p for s, p in done.items() if p}
            here = commit or pushed_commit()
            latest = newest({s: p for s, p in ends.items() if same_code(name, p["commit"], here)})
            last = newest(ends)
            if name == "evaluate_v2" and last and ends[last]["finished"]:
                latest = last  # of whatever code: vn_dev is not opened again for a result
            if latest and ends[latest]["finished"]:
                folder = ROOT / "runs" / "kaggle" / latest
                if name == "data":
                    shutil.copy(folder / "baseline.toml", ROOT / "configs" / "baseline.toml")
                    print("configs/baseline.toml updated: commit and push it before `evaluate`")
                if name == "probe":
                    shutil.copy(
                        folder / "dry_fp.json", ROOT / "experiments" / "dry_fp-i1_full.json"
                    )
                if name == "int8_gap":
                    shutil.copy(
                        folder / "int8_gap.json", ROOT / "experiments" / "int8_gap-a1_screen.json"
                    )
                if name == "infer_v2":
                    shutil.copy(
                        folder / "infer_v2.json", ROOT / "experiments" / "infer_v2-i1_full.json"
                    )
                if name == "tune":
                    shutil.copy(folder / "tune.json", ROOT / "experiments" / "tune-i1_full.json")
                if name == "evaluate_v2":
                    to = ROOT / "experiments"
                    shutil.copy(folder / "evaluate_v2.json", to / "evaluate_v2-i1_full.json")
                    shutil.copy(folder / "per_tile.json", to / "evaluate_v2-i1_full-per_tile.json")
                print(f"finished: {folder}")
                return
            # other code, but there is a checkpoint or earlier runs to go on from
            if last and (name in KEPT or (latest is None and not ends[last]["finished"])):
                latest = last
            error = ends[latest].get("error") if latest else None
            if latest and error and same_code(name, ends[latest]["commit"], here):
                raise SystemExit(f"{kernels[latest]} stopped: {error}")
            # out of time: go on with the code it started with. Stopped by an error: with the fix
            goes_on = latest and not error and not ends[latest]["finished"]
            commit = ends[latest]["commit"] if latest and goes_on else here
            current = next(s for s in SLOTS[name] if s != latest or len(SLOTS[name]) == 1)
            pins = PINNED_FOR.get(name, {})
            sources = [
                finished_input(owner, i, commit, input_commit or pins.get(i)) for i in INPUTS[name]
            ]
            if name in GPU:
                check_quota(gpu_hours)
            push(name, current, owner, sources + ([kernels[latest]] if latest else []), commit)
        while (state := status(kernels[current])) in ACTIVE:
            time.sleep(POLL)
        if state != "COMPLETE":
            folder = ROOT / "runs" / "kaggle" / current
            try:  # a failed run may have opened vn_dev
                fetch(kernels[current], current)
            except SystemExit as e:
                print(f"no output, check the log for vn_dev openings by hand: {e}")
            folder.mkdir(parents=True, exist_ok=True)
            log = folder / "error.log"
            log.write_text(kaggle("kernels", "logs", kernels[current])[1], "utf-8")
            raise SystemExit(f"{kernels[current]} ended with {state}, log: {log}")
        progress = fetch(kernels[current], current)
        if progress is None:
            raise SystemExit(f"{kernels[current]} left no progress.json, not running it again")
        commit = progress["commit"]  # a followed session may have started from older code
        states[current], current = state, None
    raise SystemExit(f"{MAX_SESSIONS} sessions and still not finished; stopping")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    # no pinned name: its session would overwrite the tiles or v1's checkpoint on Kaggle
    parser.add_argument("name", choices=[n for n in SLOTS if n not in PINNED])
    parser.add_argument("--input-commit", help="use the input run of this commit")
    hours = "GPU hours this session needs, unpacking included"
    parser.add_argument("--gpu-hours", type=float, default=MIN_QUOTA, help=hours)
    args = parser.parse_args(argv)
    run(args.name, args.input_commit, args.gpu_hours)


if __name__ == "__main__":
    main()
