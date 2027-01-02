"""dry_fp of v1, i1_full and i2_full on `dry_eval` (CPU notebook): scripts/probe_rice.py needs more
memory than the owner's PC has. v1 is the control: a rate other than the one measured on that PC
is an error.
"""

import json
from pathlib import Path

import probe_rice
from session import COMMIT, Session, need, work_dir

SWEPT = ("i1_full", "i2_full")  # runs of the sweep output, each with its env.json
EXPECTED = 0.0054143  # v1's pooled dry_fp_raw, experiments/dry_fp-v1.json


def main(
    work: Path | None = None, evaluated: Path | None = None, swept: Path | None = None
) -> dict:
    work = work or work_dir("probe")
    work.mkdir(parents=True, exist_ok=True)
    evaluated, swept = evaluated or need("evaluate"), swept or need("sweep")
    session = Session(work, "probe")
    session.write(finished=False)
    paths = {"v1": evaluated / "model-fp32.onnx"}
    paths |= {run: swept / run / "model-fp32.onnx" for run in SWEPT}
    result = probe_rice.probe(paths)
    got = result["pooled"]["all"]["v1"]["dry_fp_raw"]
    ok = got is not None and round(got, 7) == EXPECTED
    result |= {"commit": COMMIT, "control": {"expected": EXPECTED, "got": got, "ok": ok}}
    (work / "dry_fp.json").write_text(json.dumps(result, indent=1) + "\n", "utf-8", newline="\n")
    print(json.dumps(result["control"]), flush=True)
    # an "error", not a crash: the output survives, and scripts/kaggle_run.py stops on it
    error = {} if ok else {"error": f"control failed: v1 dry_fp_raw {got}, expected {EXPECTED}"}
    session.write(finished=ok, **error)
    return result


if __name__ == "__main__":
    main()
