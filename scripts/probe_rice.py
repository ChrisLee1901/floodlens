"""False alarms on dry-season cropland (`dry_fp`) for the model and the baselines, on `dry_eval`.

    uv run python scripts/probe_rice.py --out experiments/dry_fp-probe-v0.json \
        --model fp32=<path>.onnx --model int8=<path>.onnx

dry_fp = cropland pixels predicted flood / valid cropland pixels, permanent water left out, pooled
over the passes. `raw` is after the slope and 0.5 ha rules, `final` after the seasonal rule too.
A model trained with extra channels needs its run's env.json beside the .onnx: it lists them.
"""

import argparse
import csv
import hashlib
import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import fetch_gfm
import numpy as np
import onnxruntime as ort

from floodlens import aux_layers, context, sentinel
from floodlens.baselines import change_rule, load_thresholds, otsu
from floodlens.infer import predict
from floodlens.pipeline import one_hot
from floodlens.postprocess import load_config, postprocess
from floodlens.preprocess import LAYER, make_input
from floodlens.types import CLASSES, Area, Scene

PASSES = Path("data/dry_passes.csv")


def passes() -> list[Scene]:
    """The locked dry_eval passes, in file order."""
    with PASSES.open(encoding="utf-8", newline="") as f:
        return [
            Scene(
                id=r["scene_id"],
                area=r["area"],
                acquired=datetime.fromisoformat(r["acquired"]),
                platform=r["platform"],
                relative_orbit=int(r["relative_orbit"]),
                items=tuple(r["items"].split(";")),
            )
            for r in csv.DictReader(f)
            if r["set"] == "dry_eval"
        ]


def find_reference(scene: Scene, area: Area) -> Scene:
    day = scene.acquired.date()
    earlier = sentinel.find_scenes(area, day - timedelta(days=60), day)
    reference = sentinel.pick_reference(scene, earlier, area)
    if reference is None:
        raise RuntimeError(f"no reference for {scene.id}")
    return reference


def count(
    prob: np.ndarray, ctx: context.Context, day: date, valid: np.ndarray, cfg: dict | None = None
) -> dict[str, int]:
    fields = valid & ctx.cropland & ~ctx.permanent
    out = {"cropland": int(fields.sum())}
    for name, seasonal in (("raw", False), ("final", True)):
        got = postprocess(prob, ctx, day, valid, cfg, seasonal_rule=seasonal)
        out[name] = int((got[fields] == CLASSES["flood"]).sum())
    return out


def pooled(rows: list[dict[str, int]]) -> dict[str, Any]:
    total: dict[str, Any] = {k: sum(r[k] for r in rows) for k in ("cropland", "raw", "final")}
    for k in ("raw", "final"):
        total[f"dry_fp_{k}"] = total[k] / total["cropland"] if total["cropland"] else None
    return total


def channels_of(path: Path, session: Any) -> list[dict]:
    """The model's extra channels as trained: from env.json beside it, none without one."""
    env = path.with_name("env.json")
    settings = json.loads(env.read_text("utf-8"))["settings"] if env.exists() else {}
    channels = settings.get("channels", [])
    takes = session.get_inputs()[0].shape[1]
    if takes != 4 + len(channels):
        raise ValueError(f"{path} takes {takes} channels, {env} explains {4 + len(channels)}")
    return channels


def load_layers(models: dict[str, tuple[Any, list[dict]]], scene: Scene, area: Area) -> dict:
    """The stored layers all the models' channels are made from, by the code of the training."""
    names = sorted({LAYER[c["name"]] for _, channels in models.values() for c in channels})
    if "stats" in names:  # into the cache one by one: load_aux would download four at a time
        before = aux_layers.month_start(scene)
        for s in aux_layers.reference_passes(area, scene.relative_orbit, before, aux_layers.DAYS):
            sentinel.read_scene(s, area)
    return aux_layers.load_aux(names, area, scene) if names else {}


def score_pass(
    scene: Scene, area: Area, models: dict[str, tuple[Any, list[dict]]], cfg: dict | None
) -> dict:
    """{scene, reference, scores: {pixels: {method: counts}}} of one pass.

    models is {name: (session, extra channels)}.
    """
    layers = load_layers(models, scene, area)  # first: the statistics take the most memory
    reference = find_reference(scene, area)
    pre, post = sentinel.read_scene(reference, area), sentinel.read_scene(scene, area)
    ctx = context.load(area, scene.acquired.year)
    day = scene.acquired.date()
    valid = np.isfinite(np.concatenate([pre, post])).all(axis=0)
    gfm = fetch_gfm.fetch(scene, area)[0]
    probs = {
        name: predict(session, make_input(pre, post, aux=layers, channels=channels))
        for name, (session, channels) in models.items()
    }
    probs["change_rule"] = one_hot(change_rule(pre, post, *load_thresholds()))
    probs["otsu"] = one_hot(otsu(post))
    scores = {"all": {n: count(p, ctx, day, valid, cfg) for n, p in probs.items()}}
    judged = valid & (gfm != CLASSES["nodata"])
    probs["gfm"] = one_hot(gfm == 1)
    # the maps are made on all valid pixels first; only the counting is limited to GFM's
    limited = context.Context(ctx.permanent, ctx.cropland & judged, ctx.slope, ctx.seasonal)
    scores["gfm_judged"] = {n: count(p, limited, day, valid, cfg) for n, p in probs.items()}
    return {"scene": scene.id, "reference": reference.id, "scores": scores}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", action="append", required=True, help="name=path.onnx")
    args = parser.parse_args()
    result = probe({name: Path(p) for name, p in (m.split("=", 1) for m in args.model)})
    args.out.write_text(json.dumps(result, indent=1) + "\n", "utf-8", newline="\n")
    print(json.dumps(result["pooled"], indent=1))


def probe(paths: dict[str, Path]) -> dict:
    """The result of the models {name: path.onnx} over all passes."""
    sessions = {name: ort.InferenceSession(p) for name, p in paths.items()}
    models = {name: (s, channels_of(paths[name], s)) for name, s in sessions.items()}
    areas, cfg = sentinel.load_areas(), load_config()
    rows = []
    for scene in passes():
        rows.append(score_pass(scene, areas[scene.area], models, cfg))
        print(json.dumps(rows[-1]), flush=True)
    result = {
        "at": f"{datetime.now(UTC):%Y-%m-%dT%H:%M:%SZ}",
        "models": {n: hashlib.sha256(p.read_bytes()).hexdigest() for n, p in paths.items()},
        "passes_sha256": hashlib.sha256(PASSES.read_bytes()).hexdigest(),
        "postprocess": cfg,
        "change_rule": load_thresholds(),
        "pooled": {
            pixels: {m: pooled([r["scores"][pixels][m] for r in rows]) for m in by}
            for pixels, by in rows[0]["scores"].items()
        },
        "passes": rows,
    }
    return result


if __name__ == "__main__":
    main()
