"""Criterion 4: time a full run of the four areas, from the archive to the class map.

    uv run python scripts/probe_live.py --model fp32 --out runs/probe/timing.json
    uv run python scripts/probe_live.py --model v2 --out runs/probe/timing.json

Uses the same pass of each area so that every repetition does the same work: the June dry_eval one
for the Phase 0 models, V2_PASSES for v2, which goes through the live `run_pass`. Nothing from
Sentinel-1 is cached between runs. It times the run only: no flood figure is reported.
"""

import argparse
import json
import os
import platform
import re
import tempfile
import time
import tomllib
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from probe_rice import find_reference, passes

from floodlens import context, pipeline, sentinel
from floodlens.baselines import change_rule, load_thresholds
from floodlens.infer import predict
from floodlens.postprocess import load_config, postprocess
from floodlens.preprocess import make_input
from floodlens.types import Area, Scene

CONFIG = Path("configs/probe_model.toml")
MODELS = Path("runs/probe/models")
TARGET_MINUTES = 20  # a target, not a limit (ADR 0004)
TARGET_RAM_GB = 8
V2 = Path("configs/probe_v2.json")  # an entry in the form of models/production.json
# December 2026: the year of statistics behind it starts after the floods of autumn 2025 (vn_test)
V2_PASSES = (
    "hue_20261209T2243_18",
    "quang-nam_20261216T2235_120",
    "quang-ngai_20261212T1055_55",
    "le-thuy_20261217T1104_128",
)


def latest_passes() -> list[Scene]:
    return list({s.area: s for s in passes()}.values())  # file order: June comes last


def v2_passes() -> list[Scene]:
    areas, out = sentinel.load_areas(), []
    for scene_id in V2_PASSES:
        name, when, _ = scene_id.split("_")
        day = date.fromisoformat(when[:8])
        out += [s for s in sentinel.find_scenes(areas[name], day, day) if s.id == scene_id]
    if len(out) != len(V2_PASSES):
        raise SystemExit(f"not all of {V2_PASSES} are in the catalogue")
    return out


def peak_ram_gb(status: Path = Path("/proc/self/status")) -> float | None:
    """The most memory this process has held so far; None outside Linux."""
    found = re.search(r"VmHWM:\s+(\d+) kB", status.read_text()) if status.exists() else None
    return round(int(found[1]) * 1024 / 1e9, 2) if found else None  # its "kB" is KiB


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


def run_v2(scene: Scene, area: Area, spec: dict) -> dict[str, Any]:
    start = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        r = pipeline.run_pass(area, scene, Path(tmp), spec)
    if r.model != spec["name"] or r.status == "no_data":  # not the work we want to time
        raise RuntimeError(f"{r.status} by {r.model}: {', '.join(r.reasons)}")
    return {"scene": scene.id, "total_s": round(time.perf_counter() - start, 1)}


def run_all(scenes: list[Scene], run: Callable[[Scene, Area], dict], out: Path) -> bool:
    start, areas, rows = time.perf_counter(), sentinel.load_areas(), {}
    for scene in scenes:
        try:
            rows[scene.area] = run(scene, areas[scene.area])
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
        "peak_ram_gb": peak_ram_gb(),
        "target_ram_gb": TARGET_RAM_GB,
        "areas": rows,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n", "utf-8", newline="\n")
    return result["ok"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("fp32", "int8", "v2"), default="fp32")
    parser.add_argument("--out", type=Path, default=Path("runs/probe/timing.json"))
    args = parser.parse_args()
    if args.model == "v2":
        scenes, spec = v2_passes(), json.loads(V2.read_text("utf-8"))

        def run(scene: Scene, area: Area) -> dict:
            return run_v2(scene, area, spec)
    else:
        model, cfg = ort.InferenceSession(fetch_model(args.model)), load_config()
        scenes = latest_passes()

        def run(scene: Scene, area: Area) -> dict:
            return run_area(scene, area, model, cfg)

    with tempfile.TemporaryDirectory() as tmp:
        sentinel.CACHE = Path(tmp)
        ok = run_all(scenes, run, args.out)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
