"""val_macro that INT8 costs the A1 screening run (CPU notebook, Task 2B.3).

INT8 as v1 was made (evaluate.py): per_channel, calibrated on 200 train crops; the next rung only
if that loses too much. Both models are counted as training counts: the four quarters, raw argmax.
The control is FP32: another val_macro than the one of the training is an error.
"""

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import train
from evaluate import CALIBRATION, INT8
from export import quantise
from session import COMMIT, Session, need, work_dir

import data
from floodlens.infer import WINDOW
from floodlens.metrics import confusion
from floodlens.preprocess import LAYER

RUN = "a1_screen"
EXPECTED = 0.36840  # its val_macro on the GPU, experiments/val/a1_screen.json
# the same weights and tiles, only float32 on the CPU for fp16 on the GPU: v1 moved by 0.0002
TOLERANCE = 0.001
MAX_LOSS = 0.03  # val_macro, plan Task 2B.3
PARTS = ("stats_train", "stats_val", "stats_train_rest")  # of data_aux: the layers of the run


def passes(loss: float) -> bool:
    return loss <= MAX_LOSS


def score(
    session: Any, tiles: dict[str, np.ndarray], aux: dict, channels: list[dict]
) -> dict[str, np.ndarray]:
    """{tile: 4x4 confusion}, as train.validate."""
    out = {}
    for name, tile in tiles.items():
        x, label = train._quarters(tile, name, aux, channels)
        logits = np.asarray(session.run(None, {"input": x.numpy()})[0])
        out[name] = confusion(logits.argmax(1), label)
    return out


def load(
    tiles_dir: Path, trained: Path, parts: list[Path], unpacked: Path
) -> tuple[dict, dict, dict[str, np.ndarray], dict[str, np.ndarray]]:
    """(env.json, layers, train tiles, val tiles) of the run in `trained`, memory-mapped."""
    env = json.loads((trained / "env.json").read_text("utf-8"))
    if env["splits_sha256"] != hashlib.sha256(data.SPLITS.read_bytes()).hexdigest():
        raise RuntimeError(f"{trained.name} was trained on another {data.SPLITS}")
    channels = env["settings"]["channels"]
    data.unpack(tiles_dir, unpacked)
    for layer in sorted({LAYER[c["name"]] for c in channels}):
        data.unpack([p / layer for p in parts if (p / layer).is_dir()], unpacked / layer)
    splits = {s: data.load_split(s, unpacked) for s in ("train", "val")}
    aux, missing = train.load_layers(channels, splits, unpacked)
    calib, val = (
        {n: t for n, t in tiles.items() if n not in missing[s]} for s, tiles in splits.items()
    )
    if len(val) != env["val_tiles"]:
        raise RuntimeError(f"{len(val)} val tiles, the training scored {env['val_tiles']}")
    return env, aux, calib, val


def calibration(tiles: dict[str, np.ndarray], aux: dict, channels: list[dict]) -> list[np.ndarray]:
    """Model inputs of CALIBRATION train tiles, chosen as in evaluate.py."""
    crops = train.Crops(tiles, WINDOW, 1, seed=1, noise=False, aux=aux, channels=channels)
    step = max(1, len(crops) // CALIBRATION)
    return [crops[i][0].numpy()[None] for i in range(0, len(crops), step)][:CALIBRATION]


def main(
    work: Path | None = None,
    tiles_dir: Path | None = None,
    swept: Path | None = None,
    parts: list[Path] | None = None,
    unpacked: Path = Path("/tmp/tiles"),
) -> dict:
    work = work or work_dir("int8_gap")
    work.mkdir(parents=True, exist_ok=True)
    tiles_dir, swept = tiles_dir or need("data"), swept or need("sweep")
    parts = parts or [need(f"aux_{p}") for p in PARTS]
    session = Session(work, "int8_gap")
    session.write(finished=False)
    fp32 = swept / RUN / "model-fp32.onnx"
    env, aux, calib, val = load(tiles_dir, swept / RUN, parts, unpacked)
    channels = env["settings"]["channels"]

    per_tile: dict[str, dict] = {}

    def measure(name: str, path: Path) -> dict:
        per_tile[name] = score(ort.InferenceSession(path), val, aux, channels)
        counts = {m: {t: c.tolist() for t, c in by.items()} for m, by in per_tile.items()}
        (work / "val_per_tile.json").write_text(json.dumps(counts), "utf-8")
        macro, pooled = train.scores(per_tile[name])
        raw = path.read_bytes()
        out = {"val_macro": macro, "flood_iou": pooled}
        out |= {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        print(f"{name}: {out} ({session.elapsed():.0f} s)", flush=True)
        return out

    full = measure("fp32", fp32)
    got = full["val_macro"]
    ok = abs(got - EXPECTED) <= TOLERANCE
    result: dict = {
        "run": RUN,
        "commits": {"train": env["commit"], "int8_gap": COMMIT},
        "val_tiles": len(val),
        "control": {"expected": EXPECTED, "got": got, "tolerance": TOLERANCE, "ok": ok},
        "fp32": full,
        "limit": MAX_LOSS,
        "int8": {},
        "chosen": None,  # the first rung within the limit
    }
    if ok:
        batches = calibration(calib, aux, channels)
        for variant in INT8:
            path = quantise(fp32, work / f"model-int8-{variant}.onnx", variant, batches)
            rung = measure(f"int8_{variant}", path)
            rung["loss"] = got - rung["val_macro"]
            result["int8"][variant] = rung
            if passes(rung["loss"]):
                result["chosen"] = variant
                break
    (work / "int8_gap.json").write_text(json.dumps(result, indent=1) + "\n", "utf-8", newline="\n")
    print(json.dumps(result, indent=1), flush=True)
    # an "error", not a crash: the output survives, and scripts/kaggle_run.py stops on it
    error = {} if ok else {"error": f"control failed: FP32 val_macro {got}, expected {EXPECTED}"}
    session.write(finished=ok, **error)
    return result


if __name__ == "__main__":
    main()
