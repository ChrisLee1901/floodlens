"""Export the trained model and walk the INT8 ladder: `val` first, then `vn_dev` as a gate (CPU).

Raw decision rule for every method: no slope, size or season rules, which need auxiliary layers
that exist only for the live areas.
"""

import hashlib
import json
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
import train
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
from session import COMMIT, Session, need, work_dir

import data
from floodlens.baselines import change_rule, load_thresholds, otsu
from floodlens.infer import WINDOW, classify, predict
from floodlens.metrics import FLOOD, bootstrap_ci, confusion, flood_iou, paired_bootstrap_ci
from floodlens.postprocess import load_config
from floodlens.preprocess import dequantize, make_input

CALIBRATION = 200  # train crops
MAX_LOSS = 0.01  # flood IoU, criterion 5
# rungs left after per_tensor failed on vn_dev, in the order of Task 0.5 (ADR 0009)
INT8 = ("per_channel", "head_fp32")
EARLIER = Path("experiments/int8-per-tensor/evaluation.json")
# the probe trained on GEOID pixels, which a new model must beat before vn_dev is opened (ADR 0010).
# Pinned here: configs/probe_model.toml will move on to the new model.
OLD_FP32 = {
    "url": "https://github.com/ChrisLee1901/floodlens/releases/download/"
    "model-probe-v0/model-fp32.onnx",
    "sha256": "4218ec276426340e0cf171aa514ea8d589c98ea5861f95d4195aca5710844e86",
}


def export(model: torch.nn.Module, path: Path) -> Path:
    model = model.cpu().eval()
    torch.onnx.export(
        model,
        (torch.zeros(1, 4, WINDOW, WINDOW),),
        str(path),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "n"}, "logits": {0: "n"}},
        opset_version=17,
        dynamo=False,  # the new exporter only targets opset 18 and up
    )
    exported = onnx.load(path)  # it mislabels the output height and width
    for axis in (2, 3):
        exported.graph.output[0].type.tensor_type.shape.dim[axis].dim_value = WINDOW
    onnx.checker.check_model(exported)
    onnx.save(exported, path)
    return path


class _Reader(CalibrationDataReader):
    def __init__(self, batches: list[np.ndarray]):
        self.batches = iter(batches)

    def get_next(self) -> dict:
        x = next(self.batches, None)
        return {} if x is None else {"input": x}


def quantise(fp32: Path, path: Path, variant: str, batches: list[np.ndarray]) -> Path:
    """Static INT8 (QDQ), calibrated on `batches` of model input."""
    # folds the exporter's Identity nodes; without it the convolutions stay in float
    clean = path.with_suffix(".tmp")
    quant_pre_process(fp32, clean, skip_symbolic_shape=True)
    convs = [n.name for n in onnx.load(clean).graph.node if n.op_type == "Conv"]
    quantize_static(
        clean,
        path,
        _Reader(batches),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=variant != "per_tensor",
        # 7-bit weights: on CPUs without VNNI 8-bit ones overflow and change the result
        reduce_range=True,
        nodes_to_exclude=convs[-3:] if variant == "head_fp32" else [],
    )
    clean.unlink()
    return path


def passes(loss: float, where: str) -> bool:
    print(f"{where}: INT8 loses {loss:.4f} flood IoU, limit {MAX_LOSS}", flush=True)
    return loss <= MAX_LOSS


def walk_ladder(
    val_loss: dict[str, float], gate: Callable[[str], float]
) -> tuple[str | None, dict[str, float]]:
    """(first rung within the limit on val and then on vn_dev, vn_dev losses looked at).

    `gate` opens vn_dev. It is not called for a rung that fails on val, nor after a pass, so
    vn_dev can only reject a rung, never pick the better of two.
    """
    seen: dict[str, float] = {}
    for variant in INT8:
        if passes(val_loss[variant], "val"):
            seen[variant] = gate(variant)
            if passes(seen[variant], "vn_dev"):
                return variant, seen
    return None, seen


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
) -> dict[str, np.ndarray]:
    """4x4 confusion of every val tile."""
    out = {}
    for name, tile in tiles.items():
        linear = dequantize(tile[:4])
        prob = predict(session, make_input(linear[:2], linear[2:]))
        out[name] = confusion(classify(prob, flood_threshold), tile[4])
    return out


def pooled_iou(per_tile: dict[str, np.ndarray]) -> float:
    return flood_iou(np.stack(list(per_tile.values())).sum(axis=0)) or 0.0


def model_gate(new: dict[str, np.ndarray], old: dict[str, np.ndarray]) -> dict:
    """New minus old flood IoU on the same val tiles, resampling whole events (ADR 0010)."""
    if set(new) != set(old):
        raise ValueError("the gate needs both models on the same tiles")
    events = sorted({t.split("-")[0] for t in new})
    a, b = (
        [np.sum([c for t, c in m.items() if t.split("-")[0] == e], axis=0) for e in events]
        for m in (new, old)
    )
    diff = difference(a, b)
    return {
        "new_flood_iou": pooled_iou(new),
        "old_flood_iou": pooled_iou(old),
        "difference": diff,
        "resampled_by": "event",
        "events": len(events),
        "tiles": len(new),
        "passed": bool(diff["ci95"]) and diff["ci95"][0] > 0,
    }


def old_model(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "old-fp32.onnx"
    path.write_bytes(data.fetch(OLD_FP32["url"], OLD_FP32["sha256"]))
    return path


def _describe(path: Path) -> dict:
    raw = path.read_bytes()
    return {"file": path.name, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def main(
    work: Path | None = None, tiles_dir: Path | None = None, trained: Path | None = None
) -> dict:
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
    session = Session(work, "evaluate")
    print(json.dumps(train.environment(), indent=1))
    limit = load_config()["flood_threshold"]

    model = train.build_model(None)
    saved = torch.load(trained / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(saved["model"])
    fp32 = export(model, work / "model-fp32.onnx")
    crops = train.Crops(data.load_split("train", tiles_dir), WINDOW, 1, seed=1)
    step = max(1, len(crops) // CALIBRATION)
    batches = [crops[i][0].numpy()[None] for i in range(0, len(crops), step)][:CALIBRATION]
    s = ort.InferenceSession(fp32)
    with torch.no_grad():
        want = model(torch.from_numpy(batches[0])).numpy()
    gap = float(np.abs(np.asarray(s.run(None, {"input": batches[0]})[0]) - want).max())
    if gap > 1e-3:
        raise RuntimeError(f"ONNX differs from PyTorch by {gap}")

    val = data.load_split("val", tiles_dir)
    on_val = {"fp32": score_val(s, val, limit)}
    old = ort.InferenceSession(old_model(Path(tempfile.gettempdir()) / "floodlens-old"))
    on_val["old_fp32"] = score_val(old, val, limit)
    gate = model_gate(on_val["fp32"], on_val["old_fp32"])
    fp32_iou = pooled_iou(on_val["fp32"])
    print(f"model gate on val: {json.dumps(gate)} ({session.elapsed():.0f} s)", flush=True)
    paths = {v: quantise(fp32, work / f"model-int8-{v}.onnx", v, batches) for v in INT8}
    sessions = {v: ort.InferenceSession(p) for v, p in paths.items()}
    on_val |= {f"int8_{v}": score_val(m, val, limit) for v, m in sessions.items()}
    val_ious = {v: pooled_iou(on_val[f"int8_{v}"]) for v in INT8}
    val_loss = {v: fp32_iou - iou for v, iou in val_ious.items()}
    print(f"INT8 loss on val: {val_loss} ({session.elapsed():.0f} s)", flush=True)
    raw_val = {m: {t: c.tolist() for t, c in by.items()} for m, by in on_val.items()}
    (work / "val_per_tile.json").write_text(json.dumps(raw_val), "utf-8")

    per_tile: dict[str, dict] = {}
    dev_loss: dict[str, dict] = {}

    def score_dev(models: dict[str, Any], purpose: str) -> None:
        for name, tile in data.load_split("vn_dev", tiles_dir, purpose=purpose).items():
            for pixels, by in score_tile(tile, models, thresholds, limit).items():
                per_tile.setdefault(name, {}).setdefault(pixels, {}).update(by)

    def int8_gate(variant: str) -> float:
        purpose = f"criterion 5 of Phase 0, model on PC pixels: gate for INT8 {variant}"
        score_dev({f"int8_{variant}": sessions[variant]}, purpose)
        dev_loss[variant] = difference(
            [t["all"]["fp32"] for t in per_tile.values()],
            [t["all"][f"int8_{variant}"] for t in per_tile.values()],
        )
        return dev_loss[variant]["value"]

    passed = None
    if gate["passed"]:
        score_dev(
            {"fp32": s}, "criterion 2 of Phase 0, third look (ADR 0011): 1,500 tiles and dry_train"
        )
        passed, _ = walk_ladder(val_loss, int8_gate)
    else:
        print("the new model does not beat the old one on val: vn_dev stays closed", flush=True)
    models = {"fp32": _describe(fp32)} | {f"int8_{v}": _describe(p) for v, p in paths.items()}
    if passed:
        paths[passed].replace(work / "model-int8.onnx")
        models[f"int8_{passed}"]["file"] = "model-int8.onnx"
    print(f"INT8 rung that passes: {passed} ({session.elapsed():.0f} s)", flush=True)

    raw = {
        n: {p: {m: c.tolist() for m, c in by.items()} for p, by in t.items()}
        for n, t in per_tile.items()
    }
    (work / "per_tile.json").write_text(json.dumps(raw), "utf-8")
    batches[0].tofile(work / "sample_input.bin")  # for scripts/wasm/bench.mjs
    earlier = json.loads(EARLIER.read_text("utf-8"))
    result = {
        "commits": {"data": built["commit"], "train": progress["commit"], "evaluate": COMMIT},
        "model_epoch": saved["epoch"],
        "models": models,
        "onnx_vs_torch_max_logit_gap": gap,
        "change_rule": {"vh_max": thresholds[0], "drop_min": thresholds[1]},
        "val": {"tiles": len(val), "fp32_flood_iou": fp32_iou},
        "model_gate": gate,
        "int8_ladder": {
            "passed": passed,
            "limit": MAX_LOSS,
            "val": {v: {"val_flood_iou": val_ious[v], "loss": val_loss[v]} for v in INT8},
            "vn_dev_loss": dev_loss,
            "earlier": {
                "per_tensor": {
                    "model": "model-probe-v0, trained on GEOID pixels",
                    **earlier["val"]["int8"]["per_tensor"],
                    "vn_dev_loss": earlier["int8_loss_vn_dev"],
                    "commit": earlier["commits"]["evaluate"],
                }
            },
        },
        "vn_dev": {"tiles": len(per_tile), "scores": summarise(per_tile) if per_tile else {}},
    }
    text = json.dumps(result, indent=1)
    (work / "evaluation.json").write_text(text, "utf-8")
    print(text)
    session.write(finished=True)
    return json.loads(text)


if __name__ == "__main__":
    main()
