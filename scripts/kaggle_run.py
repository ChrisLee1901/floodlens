"""Run a notebook on Kaggle until it is finished: python scripts/kaggle_run.py data|train|evaluate

Checks the quota, pushes kaggle/<name>.ipynb at the current public commit, waits, and downloads
the small results to runs/kaggle/<name>/. Training that runs out of time goes on in a second
notebook: train-a and train-b take turns, each mounting the other's output. All state is on
Kaggle, so running this again follows the session in progress.
"""

import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POLL = 60
MAX_SESSIONS = 4
MIN_QUOTA = 3.5  # GPU hours left before a training session may start
SLOTS = {"data": ["data"], "train": ["train-a", "train-b"], "evaluate": ["evaluate"]}
INPUTS = {"data": [], "train": ["data"], "evaluate": ["data", "train"]}
ACTIVE = ("QUEUED", "RUNNING", "NEW_SCRIPT", "CANCEL_REQUESTED")
# everything but the tiles and the checkpoints, which stay on Kaggle
WANTED = r"^[^/]*\.(json|csv|toml|png|onnx|bin)$"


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


def finished_input(owner: str, name: str) -> str:
    """The kernel with the newest finished output of an earlier notebook."""
    found = {}
    for slot in SLOTS[name]:
        kernel = f"{owner}/floodlens-{slot}"
        if status(kernel) == "COMPLETE" and (p := fetch(kernel, slot)) and p["finished"]:
            found[kernel] = p["session"]
    if not found:
        raise SystemExit(f"no finished '{name}' run yet: python scripts/kaggle_run.py {name}")
    return max(found, key=lambda k: found[k])


def check_quota() -> None:
    out = must("quota", "-v")
    found = re.search(r"^GPU,[^,]*,([\d.]+)h,[^,]*,(\S+)", out, re.M)
    if not found:
        raise SystemExit(f"cannot read the GPU quota, nothing pushed: {out}")
    print(f"GPU quota left: {found[1]} h", flush=True)
    if float(found[1]) < MIN_QUOTA:
        raise SystemExit(f"GPU quota too low, need {MIN_QUOTA} h. Try again after {found[2]}")


def push(name: str, slot: str, owner: str, sources: list[str], commit: str) -> None:
    gpu = name == "train"
    meta = {
        "id": f"{owner}/floodlens-{slot}",
        "title": f"floodlens {slot.replace('-', ' ')}",
        "code_file": f"{name}.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": not gpu,  # the training log and curves are public
        "enable_gpu": gpu,
        "enable_internet": True,
        "kernel_sources": sources,
    }
    book = json.loads(notebook(name, commit))
    (cell,) = [c for c in book["cells"] if c["source"].startswith("COMMIT = ")]
    cell["source"] = f"COMMIT = {commit!r}"
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / f"{name}.ipynb").write_text(json.dumps(book, ensure_ascii=False), "utf-8")
        (Path(tmp) / "kernel-metadata.json").write_text(json.dumps(meta), "utf-8")
        accelerator = ["--accelerator", "NvidiaTeslaT4"] if gpu else []
        out = must("kernels", "push", "-p", tmp, *accelerator)
    print(out.strip(), flush=True)
    if "successfully pushed" not in out or "not valid" in out:
        raise SystemExit(f"push failed or lost an input: {out}")


def run(name: str) -> None:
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
            # an unfinished run comes first; it goes on with the code it started with
            of_run = {s: p for s, p in ends.items() if p["commit"] == here}
            if not of_run:
                newest = max(ends, key=lambda s: ends[s]["session"], default=None)
                if newest and not ends[newest]["finished"]:
                    of_run = {newest: ends[newest]}
            latest = max(of_run, key=lambda s: of_run[s]["session"], default=None)
            if latest and of_run[latest]["finished"]:
                folder = ROOT / "runs" / "kaggle" / latest
                if name == "data":
                    shutil.copy(folder / "baseline.toml", ROOT / "configs" / "baseline.toml")
                    print("configs/baseline.toml updated: commit and push it before `evaluate`")
                print(f"finished: {folder}")
                return
            commit = of_run[latest]["commit"] if latest else here
            current = next(s for s in SLOTS[name] if s != latest or len(SLOTS[name]) == 1)
            sources = [finished_input(owner, i) for i in INPUTS[name]]
            if name == "train":
                check_quota()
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
        states[current], current = state, None
    raise SystemExit(f"{MAX_SESSIONS} sessions and still not finished; stopping")


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in SLOTS:
        raise SystemExit(__doc__)
    run(sys.argv[1])
