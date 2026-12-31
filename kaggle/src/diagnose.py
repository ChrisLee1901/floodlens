"""Where v1 loses points on `val` (CPU notebook, Task 2B.1). It measures; it decides nothing.

For each kind of error: the val_macro gained if that error alone were fixed perfectly, over the same
activations. The fixes overlap, so their gains do not add up. It also keeps v1's probabilities and
the land cover, slope and water occurrence of `val` for the later notebooks.
"""

import json
import math
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
import train
from rasterio.features import sieve
from rasterio.warp import Resampling
from session import COMMIT, Session, need, work_dir

import data
from floodlens import context, sentinel
from floodlens.baselines import smooth_vh_db
from floodlens.infer import predict
from floodlens.metrics import FLOOD, confusion, counted_events, flood_iou, macro_flood_iou
from floodlens.postprocess import load_config
from floodlens.preprocess import dequantize, make_input
from floodlens.types import CLASSES

V1 = "full"
EXPECTED = 0.3778  # val_macro of v1's FP32 ONNX with these windows (experiments/eval-v1)
COUNTED = 21  # activations of `val` that val_macro counts
PERMANENT, IGNORE = CLASSES["permanent"], CLASSES["nodata"]
NO_VALUE = 255  # of slope and occurrence; missing land cover is WorldCover's own 0
COVER = {
    "cropland": (context.CROPLAND,),
    "trees": (10,),
    "urban": (50,),
    "wetland_water": (80, 90, 95),
    "other": (20, 30, 60, 70, 100),
    "missing": (0,),
}
DARK_DB = 10 * math.log10(sentinel.DARK_VH)
CFG = load_config()
MAX_SLOPE = CFG["max_slope_deg"]
SMALL_PIXELS = round(CFG["min_area_ha"] * 100)  # one 10 m pixel is 0.01 ha


# --- layers and probabilities


def _layer(area: Any, collection: str, asset: str, resampling: Resampling, **kw: Any) -> np.ndarray:
    try:
        return context._sparse_layer(area, collection, asset, resampling, **kw)
    except context.MissingAux:  # no item at all: missing, and counted as such
        return np.full(sentinel.grid(area)[1], np.nan, dtype="float32")


def read_aux(tile: str) -> np.ndarray:
    """(3, H, W) uint8: WorldCover 2021 code (0 = missing), slope in degrees rounded up and JRC
    water occurrence in percent (both 255 = missing)."""
    _, area, cut = data._place(tile)
    cover = _layer(
        area,
        "esa-worldcover",
        "map",
        Resampling.nearest,
        src_nodata=0,
        keep=lambda item_id: "2021" in item_id,
    )
    occurrence = _layer(area, "jrc-gsw", "occurrence", Resampling.nearest, src_nodata=255)
    dem = _layer(area, "cop-dem-glo-30", "data", Resampling.bilinear)
    dy, dx = np.gradient(dem)  # NaN here means a height the slope needs is missing
    unknown = np.isnan(dem + dy + dx)
    slope = np.where(unknown, NO_VALUE, context._slope(np.nan_to_num(dem)))
    layers = [np.nan_to_num(cover, nan=0), slope, np.nan_to_num(occurrence, nan=NO_VALUE)]
    return np.stack(layers).astype("uint8")[cut]


def pack(prob: np.ndarray) -> np.ndarray:
    """(3, H, W) probabilities -> (2, H, W) uint8: permanent and flood."""
    return np.rint(255 * prob[1:]).astype("uint8")


def classes(stored: np.ndarray) -> np.ndarray:
    """(H, W) argmax of packed probabilities; background is what the other two leave."""
    permanent, flood = stored.astype("int16")
    return np.stack([255 - permanent - flood, permanent, flood]).argmax(0).astype("uint8")


def probabilities(session: Any, tile: np.ndarray) -> np.ndarray:
    """(3, H, W) of a stored tile, with the windows of the live run."""
    linear = dequantize(tile[:4])
    return predict(session, make_input(linear[:2], linear[2:]))


# --- the perfect fixes


def edge(label: np.ndarray, px: int = 2) -> np.ndarray:
    """Pixels within `px` of a border between flood and labelled non-flood, on both sides."""

    def grow(mask: np.ndarray) -> np.ndarray:
        for axis in (0, 1):
            for _ in range(px):
                out = mask.copy()
                a, b = np.moveaxis(out, axis, 0), np.moveaxis(mask, axis, 0)
                a[1:] |= b[:-1]
                a[:-1] |= b[1:]
                mask = out
        return mask

    flood = label == FLOOD
    other = ~flood & (label != IGNORE)
    return (flood & grow(other)) | (other & grow(flood))


def small(mask: np.ndarray, pixels: int = SMALL_PIXELS) -> np.ndarray:
    """Pixels of the 8-connected clusters of `mask` with fewer than `pixels` (0.5 ha)."""
    return mask & (sieve(mask.astype("uint8"), size=pixels, connectivity=8) == 0)


def fixes(
    stored: np.ndarray,
    label: np.ndarray,
    cover: np.ndarray,
    dark: np.ndarray,
    slope: np.ndarray,
    occurrence: np.ndarray,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """{name: (prediction, label)} of one tile; `base` is v1's argmax as it is.

    `dark` is where the smoothed "after" VH is at most -19 dB: water the radar can see.
    """
    pred = classes(stored)
    water = (pred == FLOOD) | (pred == PERMANENT)
    false = (pred == FLOOD) & (label != FLOOD)
    missed = (label == FLOOD) & (pred != FLOOD)
    # as in postprocess, the size of a cluster counts all water, JRC permanent water too. Unlike it:
    # no slope rule, and flood is the argmax, not a probability of 0.5 or more
    jrc = (occurrence > context.PERMANENT_OCCURRENCE) & (occurrence != NO_VALUE)
    tiny = (pred == FLOOD) & small(water | jrc)

    def put(where: np.ndarray, value: int) -> tuple[np.ndarray, np.ndarray]:
        return np.where(where, value, pred), label

    return {
        "base": (pred, label),
        # all predicted water is flood, except where the label says it is always there
        "permanent": (np.where(water, np.where(label == PERMANENT, PERMANENT, FLOOD), pred), label),
        "edge": (pred, np.where(edge(label), IGNORE, label)),
        "cropland_fp": put(false & (cover == context.CROPLAND), 0),
        "small": put(tiny & false, 0),
        "small_rule": put(tiny, 0),  # the live 0.5 ha rule, which cannot tell false from true
        "missed_dark": put(missed & dark, FLOOD),
        "missed_bright": put(missed & ~dark, FLOOD),
        # not a row: it only says whether I3 (slope) deserves to go earlier
        "slope_fp": put(false & (slope > MAX_SLOPE) & (slope != NO_VALUE), 0),
    }


def _curve(hist: np.ndarray) -> np.ndarray:
    """(256,) flood IoU at "code >= k" from (2, 256) counts of not flood and flood pixels."""
    above = hist[:, ::-1].cumsum(axis=1)[:, ::-1]
    return above[1] / np.maximum(hist[1].sum() + above[0], 1)


def best_threshold(hist: np.ndarray) -> tuple[float, float]:
    """(threshold, flood IoU) of the best threshold on the flood probability."""
    curve = _curve(hist)
    k = int(curve.argmax())
    return k / 255, float(curve[k])


def _by_event(tiles: dict[str, np.ndarray], events: list[str]) -> dict[str, np.ndarray]:
    out: dict[str, list[np.ndarray]] = {e: [] for e in events}
    for name, c in tiles.items():
        if (event := name.split("-")[0]) in out:
            out[event].append(c)
    return {e: np.stack(c) for e, c in out.items()}


def _macro(tiles: dict[str, np.ndarray], counted: list[str]) -> float:
    return macro_flood_iou(_by_event(tiles, counted), min_flood_px=1, min_tiles=1)


def gains(per_tile: dict[str, dict[str, np.ndarray]], counted: list[str]) -> dict[str, float]:
    """{fix: val_macro after it minus `base`'s}, over the `counted` activations."""
    base = _macro(per_tile["base"], counted)
    return {n: _macro(t, counted) - base for n, t in per_tile.items() if n != "base"}


# --- side tables


def _counts(pred: np.ndarray, label: np.ndarray, where: np.ndarray) -> np.ndarray:
    """(tp, fp, fn) of the flood class on the labelled pixels of `where`."""
    where = where & (label != IGNORE)
    hit, truth = pred[where] == FLOOD, label[where] == FLOOD
    return np.array([(hit & truth).sum(), (hit & ~truth).sum(), (~hit & truth).sum()])


def _row(counts: np.ndarray) -> dict:
    tp, fp, fn = (int(v) for v in counts)
    return {"tp": tp, "fp": fp, "fn": fn, "iou": tp / (tp + fp + fn) if tp + fp + fn else None}


def _pooled(tiles: list[np.ndarray]) -> dict:
    """The same from the 4x4 confusion matrices of whole tiles."""
    c = np.sum(tiles, axis=0) if tiles else np.zeros((4, 4), "int64")
    tp = c[FLOOD, FLOOD]
    counts = np.array([tp, c[:, FLOOD].sum() - tp, c[FLOOD].sum() - tp])
    return {"tiles": len(tiles)} | _row(counts)


def _dates(tile: str) -> tuple[int, int]:
    """(days between GEOID's two images, year of the "after" one)."""
    images = data._catalog()[tile]
    pre, post = (data._day(images[k][0]) for k in ("pre", "post"))
    return (post - pre).days, post.year


def main(
    work: Path | None = None, tiles_dir: Path | None = None, trained: Path | None = None
) -> dict:
    work = work or work_dir("diagnose")
    tiles_dir, trained = tiles_dir or need("data"), trained or need("train")
    work.mkdir(parents=True, exist_ok=True)
    session = Session(work, "diagnose")
    session.write(finished=False)
    for name in ("prob", "aux"):  # written tile by tile, never added to an earlier attempt
        shutil.rmtree(work / name, ignore_errors=True)
        (work / name).mkdir(parents=True)

    val = data.load_split("val", tiles_dir)  # in memory: nothing else here needs the room
    data.download(list(val), layers=("label", "validity"))  # the tiles' grids
    data._catalog()  # once: the reading threads must not all write the file
    aux: dict[str, np.ndarray] = {}
    broken: dict[str, str] = {}
    left = data.read_split(list(val), read_aux, session, set(), broken, aux.update)
    if left or broken:  # a network error must not pass as a missing layer
        raise RuntimeError(f"layers not read: {dict(list((left | broken).items())[:5])}")
    data.write_split("val", aux, work / "aux")

    model = ort.InferenceSession(trained / V1 / "model-fp32.onnx")
    per_tile: dict[str, dict[str, np.ndarray]] = {}
    exact: dict[str, np.ndarray] = {}
    hists: dict[str, np.ndarray] = {}
    cover_counts = {g: np.zeros(3, "int64") for g in COVER}
    slope_counts = {g: np.zeros(3, "int64") for g in ("steep", "flat", "missing")}
    missing = {"cover": 0, "slope": 0, "occurrence": 0, "labelled": 0}
    for n, (name, tile) in enumerate(val.items()):
        label, (cover, slope, occurrence) = tile[4], aux[name]
        prob = probabilities(model, tile)
        exact[name] = confusion(prob.argmax(0), label)
        kept = pack(prob)
        data.write_split("val", {name: kept}, work / "prob")
        dark = smooth_vh_db(dequantize(tile[2:4])) <= DARK_DB
        fixed = fixes(kept, label, cover, dark, slope, occurrence)
        for fix, (pred, truth) in fixed.items():
            per_tile.setdefault(fix, {})[name] = confusion(pred, truth)

        valid = label != IGNORE
        codes = kept[1][valid].astype("int64") + 256 * (label[valid] == FLOOD)
        event = name.split("-")[0]
        hists[event] = hists.get(event, 0) + np.bincount(codes, minlength=512).reshape(2, 256)
        pred = fixed["base"][0]
        for group, values in COVER.items():
            cover_counts[group] += _counts(pred, label, np.isin(cover, values))
        unknown = slope == NO_VALUE
        steep = (slope > MAX_SLOPE) & ~unknown
        for group, where in (("steep", steep), ("flat", ~steep & ~unknown), ("missing", unknown)):
            slope_counts[group] += _counts(pred, label, where)
        for key, gone in (("cover", cover == 0), ("slope", unknown)):
            missing[key] += int((gone & valid).sum())
        missing["occurrence"] += int(((occurrence == NO_VALUE) & valid).sum())
        missing["labelled"] += int(valid.sum())
        if n % 50 == 0:
            print(f"{n + 1}/{len(val)} tiles, {session.elapsed():.0f} s", flush=True)

    # the activations are those of the labels as they are, fixed for every fix
    every = sorted({name.split("-")[0] for name in val})
    counted = counted_events(_by_event(per_tile["base"], every))
    macro = {"onnx": train.scores(exact)[0], "rounded": train.scores(per_tile["base"])[0]}
    checks = {
        "val_macro": abs(macro["onnx"] - EXPECTED) <= 0.002,
        "rounded": abs(macro["rounded"] - macro["onnx"]) <= 0.001,
        "activations": len(counted) == COUNTED,
        # one that lost all its flood to the band would silently leave that row's mean
        "edge_activations": counted_events(_by_event(per_tile["edge"], counted), 1, 1) == counted,
    }

    base = _by_event(per_tile["base"], counted)
    iou = {e: flood_iou(t.sum(axis=0)) or 0.0 for e, t in base.items()}
    rows: dict[str, dict] = {}
    slope_fp = 0.0
    for fix, gain in gains(per_tile, counted).items():
        after = _by_event(per_tile[fix], counted)
        each = {e: (flood_iou(t.sum(axis=0)) or 0.0) - iou[e] for e, t in after.items()}
        if fix == "slope_fp":
            slope_fp = gain
        else:
            rows[fix] = {"gain": gain, "per_activation": each}
    best = {e: best_threshold(hists[e]) for e in counted}
    curve = np.mean([_curve(hists[e]) for e in counted], axis=0)
    k, mean = int(curve.argmax()), float(np.mean(list(iou.values())))
    rows["threshold"] = {
        "gain": float(np.mean([v for _, v in best.values()])) - mean,
        "per_activation": {e: best[e][1] - iou[e] for e in counted},
        "thresholds": {e: best[e][0] for e in counted},
        "single": {"threshold": k / 255, "gain": float(curve[k]) - mean},
    }

    days = {name: _dates(name) for name in val}
    buckets = {"<=60": (0, 60), "61-200": (61, 200), ">200": (201, 10**6)}
    by_days = {
        key: _pooled([c for n, c in per_tile["base"].items() if lo <= days[n][0] <= hi])
        for key, (lo, hi) in buckets.items()
    }
    by_period = {
        key: _pooled([c for n, c in per_tile["base"].items() if (days[n][1] <= 2021) == early])
        for key, early in (("<=2021", True), (">2021", False))
    }

    result = {
        "commit": COMMIT,
        "inputs": {
            job: json.loads((folder / "progress.json").read_text("utf-8"))["commit"]
            for job, folder in (("data", tiles_dir), ("train", trained))
        },
        "tiles": len(val),
        "counted": counted,
        "checks": checks,
        "val_macro": macro,
        "rows": rows,
        "land_cover": {g: _row(c) for g, c in cover_counts.items()},
        "slope": {g: _row(c) for g, c in slope_counts.items()} | {"fp_over_limit_gain": slope_fp},
        "missing_pixels": missing,
        "by_days": by_days,
        "by_period": by_period,
    }

    def write() -> str:
        text = json.dumps(result, indent=1)
        (work / "diagnosis.json").write_text(text, "utf-8")
        return text

    write()  # before the slow last step: a crash there keeps every row
    print(f"raw weights, {session.elapsed():.0f} s", flush=True)
    raw = train.build_model(None)
    saved = torch.load(trained / V1 / "checkpoint.pt", map_location="cpu", weights_only=True)
    raw.load_state_dict(saved["model"])
    record = json.loads((trained / V1 / "val_per_tile.json").read_text("utf-8"))
    scored = {
        "raw": train.validate(raw, val, torch.device("cpu")),
        "ema": {n: np.array(record[n]) for n in val},  # v1's own record, the same quarters
    }
    result["e0"] = {k: train.scores(v)[0] for k, v in scored.items()}
    text = write()
    print(text)
    # an "error", not a crash: the output survives, and scripts/kaggle_run.py stops on it
    failed = [name for name, ok in checks.items() if not ok]
    error = {"error": f"self-checks failed: {failed}"} if failed else {}
    session.write(finished=not failed, **error)
    return json.loads(text)


if __name__ == "__main__":
    main()
