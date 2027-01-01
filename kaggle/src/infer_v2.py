"""INT8 of `i1_full`, how it is run over an image, and its probabilities (CPU notebook, ADR 0017).

In order: FP32 and INT8 scored as training counts; the dry passes read; window overlap, then
rotations, on `val` by raw argmax; the crop-shift check; the probabilities of `val` and `dry_eval`
for the threshold step; dry_fp of the argmax. No number at any other threshold is made here.

Every step is in infer_v2.json, the tiles of a step under way in val_per_tile.json: the next session
goes on from them. An error ends the notebook normally, which keeps the output.
"""

import hashlib
import json
import shutil
import traceback
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import diagnose
import numpy as np
import onnxruntime as ort
import probe_rice
import train
from evaluate import INT8
from export import quantise
from int8_gap import PARTS, calibration, load, score
from session import COMMIT, STOP, Session, find, need, work_dir

import data
from floodlens import context, sentinel
from floodlens.infer import classify, probabilities
from floodlens.metrics import confusion, counted_events, flood_iou
from floodlens.postprocess import load_config
from floodlens.preprocess import dequantize, make_input

RUN = "i1_full"
FP32 = "044f35c7c950edd7094c77ce7f494e2ea8aaeeab36305f20ef81c1e449bab404"  # SHA-256
EXPECTED, TOLERANCE = 0.4132, 0.001  # val_macro of the training
MAX_LOSS = 0.01  # val_macro, INT8 against FP32
GAIN = 0.005  # val_macro that another overlap, or the rotations, must add
OVERLAPS = (64, 128, 256)  # the first is the default
FOLDS = 5
SHIFT, SHIFT_TILES, MAX_CHANGED = 100, 20, 0.005  # pixels cut off every side; tiles; share
DRY = Path("experiments/dry_fp-i1_full.json")  # its baselines are the control of the dry passes
LAST = STOP - 10 * 60  # seconds: after this no tile is started
# model windows per val tile of every step, for the projected time; "saved" at its largest
WINDOWS = {"fp32": 4, "int8_per_channel": 4}
WINDOWS |= {f"overlap_{o}": 9 for o in OVERLAPS} | {"tta": 36, "saved": 36}
# results are only taken over from a session that had the same of these
SAME = ("infer", "preprocess", "postprocess", "metrics")
AUX_BANDS = ("label", "valid", "slope", "permanent", "cropland")  # slope, permanent: 255 unknown


class OutOfTime(Exception):
    """The next session goes on."""


def per_activation(per_tile: dict[str, np.ndarray]) -> dict[str, float]:
    """{counted activation: flood IoU}, by name."""
    by = diagnose._by_event(per_tile, sorted({n.split("-")[0] for n in per_tile}))
    return {e: flood_iou(by[e].sum(axis=0)) or 0.0 for e in counted_events(by)}


def summary(per_tile: dict[str, np.ndarray]) -> dict:
    """val_macro is the 5-fold mean: every activation is held out once, and nothing is fitted."""
    each = per_activation(per_tile)
    values = list(each.values())
    macro, pooled = train.scores(per_tile)
    out: dict = {"val_macro": macro, "flood_iou": pooled, "per_activation": each}
    return out | {"folds": [float(np.mean(values[k::FOLDS])) for k in range(FOLDS)]}


def pick(options: dict[Any, float], default: Any) -> Any:
    best = max(options, key=lambda o: options[o])
    return best if options[best] - options[default] >= GAIN else default


def changed(
    probs: Callable[[np.ndarray], np.ndarray], x: np.ndarray, valid: np.ndarray, margin: int
) -> np.ndarray:
    """[changed, compared, changed inside, compared inside]: classes of the image against those of
    the same image cut by SHIFT on every side, which moves all windows. `inside` leaves out
    `margin` pixels along the cut, where the cut image also lacks its surroundings.
    """
    at = (..., slice(SHIFT, -SHIFT), slice(SHIFT, -SHIFT))
    differs = classify(probs(x))[at] != classify(probs(x[at]))
    inner = (slice(margin, -margin),) * 2
    valid = valid[at]
    counts = [differs & valid, valid, (differs & valid)[inner], valid[inner]]
    return np.array([int(c.sum()) for c in counts])


def _write(path: Path, body: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(body, indent=1) + "\n", "utf-8", newline="\n")
    tmp.replace(path)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(
    work: Path,
    session: Session,
    tiles_dir: Path,
    swept: Path,
    parts: list[Path],
    diagnosed: Path,
    unpacked: Path,
) -> dict:
    # --- every input, before anything slow
    fp32 = swept / RUN / "model-fp32.onnx"
    if (got := _sha256(fp32)) != FP32:
        raise RuntimeError(f"{fp32} is another model: {got}")
    same = {n: _sha256(Path(f"src/floodlens/{n}.py")) for n in SAME}
    same |= {"fp32": FP32, "splits": _sha256(data.SPLITS)}
    path, counts_path = work / "infer_v2.json", work / "val_per_tile.json"
    result = json.loads(path.read_text("utf-8")) if path.exists() else {}
    if result.get("same") != same:
        if result:
            print("the earlier session ran other code or inputs: starting again", flush=True)
        for folder in ("prob", "aux", "dry"):
            shutil.rmtree(work / folder, ignore_errors=True)
        counts_path.unlink(missing_ok=True)
        result = {"run": RUN, "same": same, "sessions": [], "int8": {}, "chosen": None}
        result |= {"overlap": {}, "dry_control": [], "dry_rows": {}}
    result["sessions"].append(COMMIT)
    counts: dict[str, dict] = {}
    if counts_path.exists():
        counts = json.loads(counts_path.read_text("utf-8"))

    def save() -> None:
        _write(path, result)

    save()
    layers = data.load_split("val", diagnosed / "aux")  # cover, slope, occurrence
    catalog = data._catalog()
    env, aux, calib, val = load(tiles_dir, swept / RUN, parts, unpacked)
    channels = env["settings"]["channels"]
    if len(calib) != env["train_tiles"] - env["dry_train_tiles"]:
        raise RuntimeError(f"{len(calib)} train tiles, the training had another number")
    if layers.keys() != val.keys():
        raise RuntimeError("the layers of diagnose are not those of the val tiles")
    # the day of the "after" image, for the rules of postprocess
    result["days"] = {n: f"{data._day(catalog[n]['post'][0])}" for n in val}
    print(f"inputs complete after {session.elapsed():.0f} s", flush=True)

    def in_time() -> None:
        if session.elapsed() > LAST:
            raise OutOfTime

    def measure(step: str, one: Callable[[str], np.ndarray]) -> dict:
        """The summary of one(tile) -> 4x4 confusion over val, going on where it stopped."""
        done = counts.setdefault(step, {})
        todo, began = [n for n in val if n not in done], session.elapsed()
        try:
            for i, name in enumerate(todo, 1):
                in_time()
                done[name] = one(name).tolist()
                if i == 1 or i % 50 == 0 or i == len(todo):
                    _write(counts_path, counts)
                    now, windows = session.elapsed(), WINDOWS.get(step, 4)
                    left = (len(todo) - i) * windows
                    left += len(val) * sum(w for s, w in WINDOWS.items() if s not in counts)
                    total = now + left * (now - began) / (i * windows)
                    print(
                        f"{step}: {len(done)}/{len(val)} tiles, {now:.0f} s, projected total "
                        f"at most {total / 3600:.1f} h without the dry passes",
                        flush=True,
                    )
        finally:
            _write(counts_path, counts)
        out = summary({n: np.array(done[n]) for n in val})
        print(f"{step}: val_macro {out['val_macro']:.5f} ({session.elapsed():.0f} s)", flush=True)
        return out

    def quarters(model: Path) -> Callable[[str], np.ndarray]:
        s = ort.InferenceSession(model)
        return lambda name: score(s, {name: val[name]}, aux, channels)[name]

    # --- FP32 and INT8, scored as the training scored
    if "control" not in result:
        out = measure("fp32", quarters(fp32))
        ok = abs(out["val_macro"] - EXPECTED) <= TOLERANCE
        ok = ok and len(out["per_activation"]) == diagnose.COUNTED
        result["control"] = {"expected": EXPECTED, "tolerance": TOLERANCE, "ok": ok, "fp32": out}
        save()
    full = result["control"]["fp32"]["val_macro"]
    if not result["control"]["ok"]:
        raise RuntimeError(f"control failed: FP32 val_macro {full}, expected {EXPECTED}")
    for variant in INT8:
        if result["chosen"]:
            break
        if variant in result["int8"]:
            continue
        model, step = work / f"model-int8-{variant}.onnx", f"int8_{variant}"
        if not (model.exists() and counts.get(step)):  # the counts belong to this very file
            counts.pop(step, None)
            quantise(fp32, model, variant, calibration(calib, aux, channels))
        rung = measure(step, quarters(model))
        rung |= {"loss": full - rung["val_macro"], "limit": MAX_LOSS}
        result["int8"][variant] = rung | {"sha256": _sha256(model), "bytes": model.stat().st_size}
        if rung["loss"] <= MAX_LOSS:
            result["chosen"] = variant
        save()
    if not result["chosen"]:
        raise RuntimeError(f"INT8 loses more than {MAX_LOSS} val_macro with every variant")
    model = work / f"model-int8-{result['chosen']}.onnx"
    if _sha256(model) != result["int8"][result["chosen"]]["sha256"]:
        raise RuntimeError(f"{model} is not the file that was scored")
    int8 = ort.InferenceSession(model)

    # --- the dry passes: reads everything into the cache, so a failed read or changed images show
    # now and not after hours; the baselines need no model and must repeat the published counts
    scenes, areas = probe_rice.passes(), sentinel.load_areas()
    published = {r["scene"]: r for r in json.loads(DRY.read_text("utf-8"))["passes"]}
    for scene in scenes:
        if scene.id in result["dry_control"] or scene.id in result["dry_rows"]:
            continue
        in_time()
        row, want = probe_rice.score_pass(scene, areas[scene.area], {}), published[scene.id]
        again = {m: want["scores"]["all"][m] for m in ("change_rule", "otsu")}
        if row["scores"]["all"] != again or row["reference"] != want["reference"]:
            raise RuntimeError(f"control failed: {row}, published {again}")
        probe_rice.load_layers({RUN: (None, channels, {})}, scene, areas[scene.area])
        result["dry_control"].append(scene.id)
        save()
        print(f"{scene.id} read and as published ({session.elapsed():.0f} s)", flush=True)

    # --- how the model is run over an image
    def model_input(name: str) -> np.ndarray:
        linear = dequantize(val[name][:4])
        own = {layer: tiles[name] for layer, tiles in aux.items()}
        return make_input(linear[:2], linear[2:], aux=own, channels=channels)

    def whole(cfg: dict) -> Callable[[str], np.ndarray]:
        return lambda n: confusion(classify(probabilities(int8, model_input(n), cfg)), val[n][4])

    for overlap in OVERLAPS:
        if str(overlap) not in result["overlap"]:
            out = measure(f"overlap_{overlap}", whole({"overlap": overlap}))
            result["overlap"][str(overlap)] = out
            save()
    macros = {o: result["overlap"][str(o)]["val_macro"] for o in OVERLAPS}
    cfg: dict = {"overlap": pick(macros, OVERLAPS[0])}
    if "tta" not in result:
        result["tta"] = measure("tta", whole(cfg | {"tta": True}))
    cfg["tta"] = pick({False: macros[cfg["overlap"]], True: result["tta"]["val_macro"]}, False)
    result["cfg"], result["gain_needed"] = cfg, GAIN
    save()
    print(f"chosen: {cfg}", flush=True)

    if "crop_shift" not in result:
        names = list(val)[:: max(1, len(val) // SHIFT_TILES)][:SHIFT_TILES]
        total = np.zeros(4, "int64")
        for name in names:
            in_time()
            seen = (val[name][:4] > 0).all(axis=0)
            total += changed(
                lambda x: probabilities(int8, x, cfg), model_input(name), seen, cfg["overlap"]
            )
        share, inside = total[0] / max(total[1], 1), total[2] / max(total[3], 1)
        result["crop_shift"] = {"tiles": names, "pixels": SHIFT, "changed": float(share)}
        result["crop_shift"] |= {"changed_away_from_the_cut": float(inside), "limit": MAX_CHANGED}
        result["crop_shift"] |= {"ok": bool(share <= MAX_CHANGED)}  # recorded, it stops nothing
        save()
        print(json.dumps(result["crop_shift"]), flush=True)

    # --- what the threshold step works on
    def keep(name: str) -> np.ndarray:
        prob = probabilities(int8, model_input(name), cfg).astype("float16")
        if not np.isfinite(prob).all():
            raise RuntimeError(f"{name}: the model gave NaN")
        tile, (cover, slope, occurrence) = val[name], layers[name]
        unknown = occurrence == diagnose.NO_VALUE
        permanent = np.where(unknown, 255, occurrence > context.PERMANENT_OCCURRENCE)
        bands = [tile[4], (tile[:4] > 0).all(axis=0), slope, permanent, cover == context.CROPLAND]
        data.write_split("val", {name: prob}, work / "prob")
        data.write_split("val", {name: np.stack(bands).astype("uint8")}, work / "aux")
        return confusion(classify(prob), tile[4])

    if "saved" not in result:
        stored = [data.stored_names("val", work / folder) for folder in ("prob", "aux")]
        if any(s != set(counts.get("saved", {})) for s in stored):  # cut off between two writes
            counts.pop("saved", None)
            for folder in ("prob", "aux"):
                shutil.rmtree(work / folder, ignore_errors=True)
        for folder in ("prob", "aux"):
            (work / folder).mkdir(exist_ok=True)
        result["saved"] = measure("saved", keep) | {"aux_bands": AUX_BANDS}
        save()

    # --- dry_fp of the argmax, the reference of the gate of the threshold step
    (work / "dry").mkdir(exist_ok=True)
    rules = {k: v for k, v in load_config().items() if k != "flood_threshold"} | cfg
    for scene in scenes:
        if scene.id in result["dry_rows"]:
            continue
        in_time()

        def store(
            probs: dict, ctx: context.Context, valid: np.ndarray, to: Path = work / "dry" / scene.id
        ) -> None:
            prob = probs["int8"].astype("float16")
            np.savez_compressed(to, prob=prob, valid=valid, **asdict(ctx))

        models = {"int8": (int8, channels, rules)}
        row = probe_rice.score_pass(scene, areas[scene.area], models, keep=store)
        result["dry_rows"][scene.id] = row
        save()
        print(f"{json.dumps(row)} ({session.elapsed():.0f} s)", flush=True)
    rows = [result["dry_rows"][s.id]["scores"] for s in scenes]
    result["dry_fp"] = {"postprocess": rules, "passes_sha256": _sha256(probe_rice.PASSES)} | {
        pixels: {m: probe_rice.pooled([r[pixels][m] for r in rows]) for m in by}
        for pixels, by in rows[0].items()
    }
    save()
    return result


def main(
    work: Path | None = None,
    tiles_dir: Path | None = None,
    swept: Path | None = None,
    parts: list[Path] | None = None,
    diagnosed: Path | None = None,
    previous: Path | None = None,
    unpacked: Path = Path("/tmp/tiles"),
) -> dict:
    """progress.json of the session."""
    previous = previous or find("infer_v2")
    work = work or work_dir("infer_v2")
    work.mkdir(parents=True, exist_ok=True)
    before = json.loads((previous / "progress.json").read_text("utf-8")) if previous else {}
    session = Session(work, "infer_v2", number=before.get("session", 0) + 1)
    session.write(finished=False)
    try:
        if previous and previous != work:
            for name in ("prob", "aux", "dry"):
                if (previous / name).is_dir():
                    shutil.copytree(previous / name, work / name, copy_function=shutil.copyfile)
            for old in (*previous.glob("model-int8-*.onnx"), *previous.glob("*.json")):
                if old.name != "progress.json":
                    shutil.copyfile(old, work / old.name)
        tiles_dir, swept = tiles_dir or need("data"), swept or need("sweep")
        diagnosed = diagnosed or need("diagnose")
        parts = parts or [need(f"aux_{p}") for p in PARTS]
        run(work, session, tiles_dir, swept, parts, diagnosed, unpacked)
    except OutOfTime:
        session.write(finished=False)
    except (sentinel.ReadFailed, context.MissingAux) as e:
        # once: the next session reads again. Twice: an "error" stops scripts/kaggle_run.py
        traceback.print_exc()
        again = {"error": f"unreadable in two sessions: {e}"} if "left" in before else {}
        session.write(finished=False, left=str(e), **again)
    except Exception as e:  # returning keeps the output
        traceback.print_exc()
        session.write(finished=False, error=f"{type(e).__name__}: {e}")
    else:
        session.write(finished=True)
    return json.loads((work / "progress.json").read_text("utf-8"))


if __name__ == "__main__":
    main()
