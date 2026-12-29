"""Stop before Kaggle's 12 h limit, resume in the next session, find earlier outputs."""

import json
import os
import subprocess
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

STOP = 11.5 * 3600  # seconds; the rest is for the plots and for Kaggle to save the output
ON_KAGGLE = Path("/kaggle/working").is_dir()
INPUT = Path("/kaggle/input") if ON_KAGGLE else Path("runs/kaggle")
COMMIT = os.environ.get("FLOODLENS_COMMIT", "local")


def work_dir(job: str) -> Path:
    path = Path("/kaggle/working") if ON_KAGGLE else INPUT / job
    path.mkdir(parents=True, exist_ok=True)
    return path


def find(job: str, root: Path = INPUT) -> Path | None:
    """The mounted output folder of an earlier notebook (Kaggle has changed the mount path)."""
    for path in sorted(root.rglob("progress.json")):
        if json.loads(path.read_text("utf-8"))["job"] == job:
            return path.parent
    return None


def need(job: str) -> Path:
    folder = find(job)
    if folder is None:
        raise FileNotFoundError(f"no output of the '{job}' notebook under {INPUT}")
    return folder


def session_age() -> float:
    """Seconds since the Kaggle session (process 1) started; 5 minutes when unreadable."""
    try:
        cmd = ["ps", "-o", "etimes=", "-p", "1"]
        return float(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)
    except (OSError, ValueError, subprocess.SubprocessError):
        return 300.0


class Session:
    """`progress.json` tells scripts/kaggle_run.py whether another session is needed."""

    def __init__(
        self,
        work: Path,
        job: str,
        clock: Callable[[], float] = time.monotonic,
        elapsed0: float | None = None,
        number: int = 1,
    ):
        self.work, self.job, self.clock, self.number = work, job, clock, number
        self.offset = (session_age() if elapsed0 is None else elapsed0) - clock()

    def elapsed(self) -> float:
        return self.offset + self.clock()

    def write(self, finished: bool, **info: object) -> None:
        body = {
            "job": self.job,
            "commit": COMMIT,
            "session": self.number,
            "at": f"{datetime.now(UTC):%Y-%m-%dT%H:%M:%SZ}",
            "finished": finished,
            "hours": round(self.elapsed() / 3600, 3),
            **info,
        }
        tmp = self.work / "progress.tmp"
        tmp.write_text(json.dumps(body, indent=1), "utf-8")
        tmp.replace(self.work / "progress.json")

    def run_epochs(self, start: int, total: int, step: Callable[[int], None]) -> bool:
        """step(epoch) trains one epoch and saves the checkpoint. True when all are done.

        An epoch only starts if one as long as the slowest so far still ends before STOP.
        """
        self.write(finished=start >= total, epoch=start)
        slowest = 0.0
        for epoch in range(start, total):
            began = self.elapsed()
            if began + slowest > STOP:
                return False
            step(epoch)
            slowest = max(slowest, self.elapsed() - began)
            self.write(finished=epoch + 1 >= total, epoch=epoch + 1)
        return True
