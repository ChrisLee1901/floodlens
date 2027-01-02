"""Temperature, threshold and post-processing of `i1_full` INT8 (CPU notebook, ADR 0016, 0017).

scripts/tune_postprocess.py on the output of infer_v2. All the rules are in that file; tune.json is
the result. An error ends the notebook normally, which keeps the output.
"""

import json
import shutil
import traceback
from pathlib import Path

import tune_postprocess
from session import STOP, Session, find, need, work_dir

LAST = STOP - 10 * 60  # seconds: after this no tile is started


class OutOfTime(Exception):
    """The next session goes on."""


def main(
    work: Path | None = None, source: Path | None = None, previous: Path | None = None
) -> dict:
    """progress.json of the session."""
    previous = previous or find("tune")
    work = work or work_dir("tune")
    work.mkdir(parents=True, exist_ok=True)
    before = json.loads((previous / "progress.json").read_text("utf-8")) if previous else {}
    session = Session(work, "tune", number=before.get("session", 0) + 1)
    session.write(finished=False)

    def in_time() -> None:
        if session.elapsed() > LAST:
            raise OutOfTime

    try:
        state = previous / tune_postprocess.STATE if previous else None
        if state and state.exists() and previous != work:
            shutil.copyfile(state, work / state.name)
        tune_postprocess.run(source or need("infer_v2"), work, in_time)
    except OutOfTime:
        session.write(finished=False)
    except Exception as e:  # returning keeps the output
        traceback.print_exc()
        session.write(finished=False, error=f"{type(e).__name__}: {e}")
    else:
        session.write(finished=True)
    return json.loads((work / "progress.json").read_text("utf-8"))


if __name__ == "__main__":
    main()
