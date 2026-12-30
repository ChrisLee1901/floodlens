"""Export v1 and pick its INT8 rung on `val`, then score it on `vn_dev` once (CPU, ADR 0014).

`vn_dev` may only reject. Raw decision rule for every method: no slope, size or season rules,
which need auxiliary layers that exist only for the live areas.
"""

import hashlib
import json
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
import train
from export import check_gap, export, quantise
from session import COMMIT, Session, need, work_dir

import data
from floodlens.baselines import change_rule, load_thresholds, otsu
from floodlens.infer import WINDOW, classify, predict
from floodlens.metrics import FLOOD, bootstrap_ci, confusion, flood_iou, paired_bootstrap_ci
from floodlens.postprocess import load_config
from floodlens.preprocess import dequantize, make_input

# the run of configs/train.toml chosen by docs/ablation.md; unset until then
V1 = ""
CALIBRATION = 200  # train crops
MAX_LOSS = 0.01  # flood IoU
INT8 = ("per_channel", "head_fp32")  # per_tensor was dropped (ADR 0009)


def passes(loss: float, where: str) -> bool:
    print(f"{where}: INT8 loses {loss:.4f} flood IoU, limit {MAX_LOSS}", flush=True)
    return loss <= MAX_LOSS


def score_tile(
    tile: np.ndarray,
    models: dict[str, Any],
    thresholds: tuple[float, float],
    flood_threshold: float,
) -> dict[str, dict[str, np.ndarray]]:
    """{pixels: {method: 4x4 confusion}} of one vn_dev tile.

    `all`: labelled pixels with both images. `gfm_judged`: those that GFM assessed as well.
    `geoid_pair`: GEOID's own images, a side column that no decision uses.
    """
    label, gfm = tile[4], tile[9]
    out = {}
    for pixels, codes in (("all", tile[:4]), ("geoid_pair", tile[5:9])):
        truth = np.where((codes > 0).all(axis=0), label, data.IGNORE)
        linear = dequantize(codes)
        pre, post = linear[:2], linear[2:]
        x = make_input(pre, post)
        maps = {n: classify(predict(m, x), flood_threshold) for n, m in models.items()}
        maps["change_rule"] = change_rule(pre, post, *thresholds) * FLOOD
        maps["otsu"] = otsu(post) * FLOOD  # all water, permanent too: it sees no "before"
        out[pixels] = {n: confusion(m, truth) for n, m in maps.items()}
        if pixels == "all":
            judged = np.where(gfm == data.IGNORE, data.IGNORE, truth)
            maps["gfm"] = (gfm == 1) * FLOOD
            out["gfm_judged"] = {n: confusion(m, judged) for n, m in maps.items()}
    return out


def _ratio(a: int, b: int) -> float | None:
    return float(a / b) if b else None


def difference(a: list[np.ndarray], b: list[np.ndarray]) -> dict:
    """Pooled flood IoU(a) - IoU(b) with its paired 95% interval over tiles."""
    p, q = flood_iou(np.sum(a, axis=0)), flood_iou(np.sum(b, axis=0))
    value = None if p is None or q is None else p - q
    return {"value": value, "ci95": paired_bootstrap_ci(a, b)}


def summarise(per_tile: dict[str, dict]) -> dict:
    out: dict = {}
    tiles = list(per_tile.values())
    for pixels in tiles[0]:
        rule = [t[pixels]["change_rule"] for t in tiles]
        out[pixels] = {}
        for method in tiles[0][pixels]:
            each = [t[pixels][method] for t in tiles]
            c = np.stack(each).sum(axis=0)
            out[pixels][method] = {
                "flood_iou": flood_iou(c),
                "ci95": bootstrap_ci(each),
                "precision": _ratio(c[FLOOD, FLOOD], c[:, FLOOD].sum()),
                "recall": _ratio(c[FLOOD, FLOOD], c[FLOOD].sum()),
                "pixels": int(c.sum()),
                "minus_change_rule": difference(each, rule),
            }
    return out


def score_val(
    session: Any, tiles: dict[str, np.ndarray], flood_threshold: float
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """4x4 confusion of every val tile, by the live rule and by raw argmax (for val_macro)."""
    live, argmax = {}, {}
    for name, tile in tiles.items():
        linear = dequantize(tile[:4])
        prob = predict(session, make_input(linear[:2], linear[2:]))
        live[name] = confusion(classify(prob, flood_threshold), tile[4])
        argmax[name] = confusion(prob.argmax(0), tile[4])
    return live, argmax


def score_baselines(
    tiles: dict[str, np.ndarray], thresholds: tuple[float, float]
) -> dict[str, dict[str, np.ndarray]]:
    """{baseline: {tile: 4x4 confusion}} on val."""
    out: dict[str, dict] = {"change_rule": {}, "otsu": {}}
    for name, tile in tiles.items():
        linear = dequantize(tile[:4])
        pre, post = linear[:2], linear[2:]
        out["change_rule"][name] = confusion(change_rule(pre, post, *thresholds) * FLOOD, tile[4])
        out["otsu"][name] = confusion(otsu(post) * FLOOD, tile[4])
    return out


def _describe(path: Path) -> dict:
    raw = path.read_bytes()
    return {"file": path.name, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def main(
    work: Path | None = None,
    tiles_dir: Path | None = None,
    trained: Path | None = None,
    unpacked: Path = Path("/tmp/tiles"),
) -> dict:
    runs = tomllib.loads(train.CONFIG.read_text("utf-8"))["runs"]
    if V1 not in runs:
        raise RuntimeError(
            f"set V1 in kaggle/src/evaluate.py to the selected run, one of {list(runs)}, "
            "then rebuild the notebooks, commit and push"
        )
    work = work or work_dir("evaluate")
    work.mkdir(parents=True, exist_ok=True)
    tiles_dir, trained = tiles_dir or need("data"), trained or need("train")
    thresholds = load_thresholds()
    if load_thresholds(tiles_dir / "baseline.toml") != thresholds:
        raise RuntimeError(
            "configs/baseline.toml is not the one from the val sweep: commit and push it first"
        )
    progress = json.loads((trained / "progress.json").read_text("utf-8"))
    built = json.loads((tiles_dir / "progress.json").read_text("utf-8"))
    if not progress["finished"]:
        raise RuntimeError(f"training is not finished: {progress}")
    training = json.loads((trained / V1 / "env.json").read_text("utf-8"))
    session = Session(work, "evaluate")
    print(json.dumps(train.environment(), indent=1))
    limit = load_config()["flood_threshold"]

    # the flags of the run: a post_only model built as a full one loads silently and is wrong
    model = train.build_model(None, runs[V1]["pre"])
    saved = torch.load(trained / V1 / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(saved["model"])
    fp32 = export(model, work / "model-fp32.onnx")
    data.unpack(tiles_dir, unpacked)  # train and val memory-mapped; vn_dev is not unpacked
    crops = train.Crops(data.load_split("train", unpacked), WINDOW, 1, seed=1, noise=False)
    step = max(1, len(crops) // CALIBRATION)
    batches = [crops[i][0].numpy()[None] for i in range(0, len(crops), step)][:CALIBRATION]
    batches[0].tofile(work / "sample_input.bin")  # for scripts/wasm/bench.mjs
    gap = check_gap(model, fp32, batches[0])

    val = data.load_split("val", unpacked)
    s = ort.InferenceSession(fp32)
    on_val, argmax = {}, {}
    on_val["fp32"], argmax["fp32"] = score_val(s, val, limit)
    iou, macro = train.scores(on_val["fp32"])[1], train.scores(argmax["fp32"])[0]
    models = {"fp32": _describe(fp32)}
    ladder: dict[str, dict] = {}
    chosen = None
    for variant in INT8:
        name = f"int8_{variant}"
        path = quantise(fp32, work / f"model-int8-{variant}.onnx", variant, batches)
        int8 = ort.InferenceSession(path)
        on_val[name], argmax[name] = score_val(int8, val, limit)
        int8_iou, int8_macro = train.scores(on_val[name])[1], train.scores(argmax[name])[0]
        ladder[variant] = {"flood_iou": int8_iou, "loss": iou - int8_iou}
        ladder[variant] |= {"val_macro": int8_macro, "val_macro_loss": macro - int8_macro}
        models[name] = _describe(path)
        print(f"{variant} on val: {ladder[variant]} ({session.elapsed():.0f} s)", flush=True)
        if passes(ladder[variant]["loss"], "val"):
            chosen = variant
            break
    baselines = score_baselines(val, thresholds)
    beside = {"fp32": on_val["fp32"]} | baselines
    val_scores = summarise({t: {"all": {m: by[t] for m, by in beside.items()}} for t in val})["all"]
    for method, score in val_scores.items():  # a baseline has one map, so no argmax of its own
        score["val_macro"] = train.scores(argmax.get(method, beside[method]))[0]
    on_val |= baselines | {f"{m}_argmax": by for m, by in argmax.items()}
    raw_val = {m: {t: c.tolist() for t, c in by.items()} for m, by in on_val.items()}
    (work / "val_per_tile.json").write_text(json.dumps(raw_val), "utf-8")
    result: dict = {
        "run": V1,
        "commits": {"data": built["commit"], "train": training["commit"], "evaluate": COMMIT},
        "training": training,
        "model_epoch": saved["epoch"],
        "models": models,
        "onnx_vs_torch_max_logit_gap": gap,
        "change_rule": {"vh_max": thresholds[0], "drop_min": thresholds[1]},
        # flood_iou by the live rule, val_macro by raw argmax (Task 2.3)
        "val": {
            "tiles": len(val),
            "flood_iou": iou,
            "val_macro": macro,
            "scores": val_scores,
            "gfm": "not compared: the val tiles have no GFM layer",
        },
        "int8_ladder": {"chosen": chosen, "limit": MAX_LOSS, "val": ladder},
        "vn_dev": None,
    }

    def write() -> None:
        (work / "evaluation.json").write_text(json.dumps(result, indent=1), "utf-8")

    write()
    if chosen:  # the single look, last: an earlier crash must not cost a second one
        name = f"int8_{chosen}"
        scorers = {"fp32": s, name: ort.InferenceSession(work / f"model-int8-{chosen}.onnx")}
        purpose = f"Phase 2: v1 {V1}, FP32 and INT8 {chosen}, single look"
        dev = data.load_split("vn_dev", tiles_dir, purpose=purpose)
        per_tile = {n: score_tile(t, scorers, thresholds, limit) for n, t in dev.items()}
        raw = {
            n: {p: {m: c.tolist() for m, c in by.items()} for p, by in t.items()}
            for n, t in per_tile.items()
        }
        (work / "per_tile.json").write_text(json.dumps(raw), "utf-8")
        loss = difference(
            [t["all"]["fp32"] for t in per_tile.values()],
            [t["all"][name] for t in per_tile.values()],
        )
        accepted = loss["value"] is not None and passes(loss["value"], "vn_dev")
        if accepted:
            (work / f"model-int8-{chosen}.onnx").replace(work / "model-int8.onnx")
            models[name]["file"] = "model-int8.onnx"
        result["vn_dev"] = {
            "tiles": len(per_tile),
            "int8_loss": loss,
            "int8_accepted": accepted,
            "scores": summarise(per_tile),
        }
        write()
    text = json.dumps(result, indent=1)
    print(text)
    session.write(finished=True)
    return json.loads(text)


if __name__ == "__main__":
    main()
