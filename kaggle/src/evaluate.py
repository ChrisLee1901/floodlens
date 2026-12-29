"""Export the trained model, choose its INT8 form on `val`, then open `vn_dev` once (CPU).

Raw decision rule for every method: no slope, size or season rules, which need auxiliary layers
that exist only for the live areas.
"""

import hashlib
import json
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
# in this order (Task 0.5), the first one losing at most MAX_LOSS on val wins
INT8 = ("per_tensor", "per_channel", "head_fp32")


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


def choose_int8[T](
    fp32_iou: float, build: Callable[[str], T], score: Callable[[T], float]
) -> tuple[str, T, dict]:
    """(variant, model, table of what was tried), decided on val only."""
    tried: dict[str, tuple[T, float]] = {}
    for variant in INT8:
        model = build(variant)
        tried[variant] = (model, score(model))
        if fp32_iou - tried[variant][1] <= MAX_LOSS:
            break
    name = max(tried, key=lambda v: tried[v][1])
    table = {v: {"val_flood_iou": s, "loss": fp32_iou - s} for v, (_, s) in tried.items()}
    return name, tried[name][0], table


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


def val_iou(session: Any, tiles: dict[str, np.ndarray], flood_threshold: float) -> float:
    total = np.zeros((4, 4), "int64")
    for tile in tiles.values():
        linear = dequantize(tile[:4])
        prob = predict(session, make_input(linear[:2], linear[2:]))
        total += confusion(classify(prob, flood_threshold), tile[4])
    return flood_iou(total) or 0.0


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
    fp32_iou = val_iou(s, val, limit)
    print(f"val flood IoU, FP32: {fp32_iou:.4f} ({session.elapsed():.0f} s)", flush=True)
    variant, int8, table = choose_int8(
        fp32_iou,
        lambda v: quantise(fp32, work / f"int8-{v}.onnx", v, batches),
        lambda p: val_iou(ort.InferenceSession(p), val, limit),
    )
    int8 = int8.replace(work / "model-int8.onnx")
    for other in work.glob("int8-*.onnx"):
        other.unlink()
    print(f"INT8 on val: {table}, using {variant} ({session.elapsed():.0f} s)", flush=True)

    # everything is decided; vn_dev only measures
    dev = data.load_split("vn_dev", tiles_dir, purpose="Task 0.3: criteria 2 and 5 of Phase 0")
    sessions = {"fp32": s, "int8": ort.InferenceSession(int8)}
    per_tile = {n: score_tile(t, sessions, thresholds, limit) for n, t in dev.items()}
    raw = {
        n: {p: {m: c.tolist() for m, c in by.items()} for p, by in t.items()}
        for n, t in per_tile.items()
    }
    (work / "per_tile.json").write_text(json.dumps(raw), "utf-8")
    batches[0].tofile(work / "sample_input.bin")  # for scripts/wasm/bench.mjs
    result = {
        "commits": {"data": built["commit"], "train": progress["commit"], "evaluate": COMMIT},
        "model_epoch": saved["epoch"],
        "models": {"fp32": _describe(fp32), "int8": {**_describe(int8), "variant": variant}},
        "onnx_vs_torch_max_logit_gap": gap,
        "change_rule": {"vh_max": thresholds[0], "drop_min": thresholds[1]},
        "val": {"tiles": len(val), "fp32_flood_iou": fp32_iou, "int8": table},
        "vn_dev": {"tiles": len(dev), "scores": summarise(per_tile)},
        "int8_loss_vn_dev": difference(
            [t["all"]["fp32"] for t in per_tile.values()],
            [t["all"]["int8"] for t in per_tile.values()],
        ),
    }
    text = json.dumps(result, indent=1)
    (work / "evaluation.json").write_text(text, "utf-8")
    print(text)
    session.write(finished=True)
    return json.loads(text)


if __name__ == "__main__":
    main()
