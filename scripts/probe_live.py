"""Criterion 4: time a full run of the four areas, from the archive to the class map.

    uv run python scripts/probe_live.py --model fp32 --out runs/probe/timing.json

Uses the June dry_eval pass of each area so that every repetition does the same work. Nothing
from Sentinel-1 is cached between runs. It times the run only: no flood figure is reported.
"""

import argparse
import json
import os
import platform
import tempfile
import time
import tomllib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from probe_rice import find_reference, passes

from floodlens import context, sentinel
from floodlens.baselines import change_rule, load_thresholds
from floodlens.infer import predict
from floodlens.postprocess import load_config, postprocess
from floodlens.preprocess import make_input
from floodlens.types import Area, Scene

CONFIG = Path("configs/probe_model.toml")
MODELS = Path("runs/probe/models")
TARGET_MINUTES = 20  # a target, not a limit (ADR 0004)


def latest_passes() -> list[Scene]:
    return list({s.area: s for s in passes()}.values())  # file order: June comes last


def fetch_model(name: str, config: Path = CONFIG) -> Path:
    entries = tomllib.loads(config.read_text("utf-8"))
    if name not in entries:
        raise SystemExit(f"no {name} entry in {config}")
    url, sha256 = entries[name]["url"], entries[name]["sha256"]
    path = MODELS / f"model-{name}.onnx"
    if not path.exists() or context._sha256(path) != sha256:
        context._download(url, sha256, path)
    return path


def run_area(scene: Scene, area: Area, model: Any, cfg: dict) -> dict[str, Any]:
    clock = [time.perf_counter()]
    out: dict[str, Any] = {"scene": scene.id}

    def lap(name: str) -> None:
        clock.append(time.perf_counter())
        out[f"{name}_s"] = round(clock[-1] - clock[-2], 1)

    ctx = context.load(area, scene.acquired.year)
    lap("aux")
    reference = find_reference(scene, area)
    lap("find_reference")  # reads the target pass and the VH band of every candidate
    pre, post = sentinel.read_scene(reference, area), sentinel.read_scene(scene, area)
    lap("read_reference")
    prob = predict(model, make_input(pre, post))
    lap("infer")
    valid = np.isfinite(np.concatenate([pre, post])).all(axis=0)
    postprocess(prob, ctx, scene.acquired.date(), valid, cfg)
    change_rule(pre, post, *load_thresholds())
    lap("postprocess")
    out["total_s"] = round(clock[-1] - clock[0], 1)
    return out


def run_all(model: Any, cfg: dict, out: Path) -> bool:
    start, areas, rows = time.perf_counter(), sentinel.load_areas(), {}
    for scene in latest_passes():
        try:
            rows[scene.area] = run_area(scene, areas[scene.area], model, cfg)
        except Exception as e:  # one area failing must not hide the timings of the others
            rows[scene.area] = {"scene": scene.id, "error": f"{type(e).__name__}: {e}"}
        print(scene.area, rows[scene.area], flush=True)
    minutes = (time.perf_counter() - start) / 60
    result = {
        "at": f"{datetime.now(UTC):%Y-%m-%dT%H:%M:%SZ}",
        "machine": f"{platform.system()} {platform.machine()}, {os.cpu_count()} CPUs",
        "ok": not any("error" in r for r in rows.values()),
        "minutes": round(minutes, 2),
        "target_minutes": TARGET_MINUTES,
        "target_met": minutes <= TARGET_MINUTES,
        "areas": rows,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n", "utf-8", newline="\n")
    return result["ok"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("fp32", "int8"), default="fp32")
    parser.add_argument("--out", type=Path, default=Path("runs/probe/timing.json"))
    args = parser.parse_args()
    model = ort.InferenceSession(fetch_model(args.model))
    with tempfile.TemporaryDirectory() as tmp:
        sentinel.CACHE = Path(tmp)
        ok = run_all(model, load_config(), args.out)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
