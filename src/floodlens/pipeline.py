"""One pass of one area -> a class map and a PassResult in <out>/<scene id>/.

Anything missing gives `no_data` with areas of None: it must never read as "no flood".
"""

import hashlib
import json
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path

import numpy as np
import rasterio

from floodlens import context, sentinel
from floodlens.baselines import change_rule, load_thresholds
from floodlens.postprocess import postprocess
from floodlens.types import CLASSES, Area, PassResult, Scene

MODEL = "change-rule-v1"
MIN_COVERAGE = 0.6
KM2_PER_PIXEL = 1e-4  # 10 m grid


def one_hot(flood: np.ndarray) -> np.ndarray:
    """A yes/no mask as probabilities, so a baseline goes through the same `postprocess`."""
    return np.stack([~flood, np.zeros_like(flood), flood]).astype("float32")


def _no_data(
    scene: Scene, reason: str, reference: Scene | None = None, valid_fraction: float = 0.0
) -> PassResult:
    return PassResult(
        scene_id=scene.id,
        reference_id=reference.id if reference else None,
        status="no_data",
        reasons=(reason,),
        model=MODEL,
        flood_km2=None,
        seasonal_km2=None,
        permanent_km2=None,
        valid_fraction=valid_fraction,
        rule_iou=None,
        files={},
    )


def _write_mask(path: Path, mask: np.ndarray, area: Area) -> str:
    transform, (height, width) = sentinel.grid(area)
    tmp = path.with_suffix(".tmp")
    with rasterio.open(
        tmp,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype="uint8",
        crs=f"EPSG:{area.epsg}",
        transform=transform,
        nodata=CLASSES["nodata"],
        compress="deflate",
    ) as dst:
        dst.write(mask, 1)
    tmp.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _map(area: Area, scene: Scene, mask_path: Path) -> PassResult:
    post = sentinel.read_scene(scene, area)
    # checked first: pick_reference also returns None for a pass without imagery
    if not np.isfinite(post).all(axis=0).any():
        return _no_data(scene, "low_coverage")
    day = scene.acquired.date()
    earlier = sentinel.find_scenes(area, day - timedelta(days=60), day)
    reference = sentinel.pick_reference(scene, earlier, area)
    if reference is None:
        return _no_data(scene, "no_reference")
    pre = sentinel.read_scene(reference, area)
    valid = np.isfinite(np.concatenate([pre, post])).all(axis=0)
    fraction = float(valid.mean())
    if not fraction:
        return _no_data(scene, "low_coverage", reference)

    # December belongs to the next year's season (ADR 0012)
    ctx = context.load(area, day.year + (day.month == 12))
    flood = change_rule(pre, post, *load_thresholds())
    mask = postprocess(one_hot(flood), ctx, day, valid)
    km2 = {name: float((mask == code).sum()) * KM2_PER_PIXEL for name, code in CLASSES.items()}
    low = fraction < MIN_COVERAGE
    return PassResult(
        scene_id=scene.id,
        reference_id=reference.id,
        status="low_confidence" if low else "ok",
        reasons=("low_coverage",) if low else (),
        model=MODEL,
        flood_km2=km2["flood"],
        seasonal_km2=km2["seasonal"],
        permanent_km2=km2["permanent"],
        valid_fraction=fraction,
        rule_iou=None,
        files={mask_path.name: _write_mask(mask_path, mask, area)},
    )


def run_pass(area: Area, scene: Scene, out: Path) -> PassResult:
    folder = out / scene.id
    folder.mkdir(parents=True, exist_ok=True)
    mask_path = folder / "mask.tif"
    record = folder / "pass.json"
    for old in (mask_path, record):  # a failed rerun must not leave the old result behind
        old.unlink(missing_ok=True)
    try:
        result = _map(area, scene, mask_path)
    except sentinel.ReadFailed as e:
        print(e)
        result = _no_data(scene, "read_failed")
    except context.MissingAux as e:  # without permanent water there is no honest map
        print(e)
        result = _no_data(scene, "aux_missing")
    tmp = record.with_suffix(".tmp")
    tmp.write_text(json.dumps(asdict(result), indent=1) + "\n", "utf-8", newline="\n")
    tmp.replace(record)
    return result
