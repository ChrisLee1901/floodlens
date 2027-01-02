"""One pass of one area -> a class map and a PassResult in <out>/<scene id>/.

A pass without imagery, reference or permanent water gives `no_data` with areas of None; a model
that cannot run gives way to change_rule, `low_confidence`. Neither may read as "no flood".
"""

import hashlib
import json
from dataclasses import asdict, replace
from datetime import timedelta
from pathlib import Path

import numpy as np
import onnxruntime as ort
import rasterio

from floodlens import aux_layers, context, production, sentinel
from floodlens.baselines import change_rule, load_thresholds
from floodlens.infer import probabilities
from floodlens.postprocess import postprocess
from floodlens.preprocess import LAYER, make_input
from floodlens.types import CLASSES, Area, PassResult, Scene

MODEL = "change-rule-v1"
MIN_COVERAGE = 0.6
MIN_STATS = 0.9  # share of the valid pixels with multi-date statistics (ADR 0017)
KM2_PER_PIXEL = 1e-4  # 10 m grid
MIN_RULE_IOU = 0.3  # a model this far from change_rule ... (phase 7 plan, ADR 0018)
MIN_DISAGREE_KM2 = 5.0  # ... over more than this much flood is `low_confidence`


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


def _model_prob(
    model: dict, area: Area, scene: Scene, pre: np.ndarray, post: np.ndarray, valid: np.ndarray
) -> np.ndarray | None:
    """Class probabilities of an onnx model, None for a rule. Raises ModelMissing or MissingAux."""
    path = production.fetch(model)
    if path is None:
        return None
    channels = model["inputs"][4:]  # after the four radar ones
    names = {LAYER[c["name"]] for c in channels}
    try:
        layers = aux_layers.load_aux(sorted(names - {"stats"}), area, scene)
    except sentinel.ReadFailed as e:  # the pass itself was read: the rule can still map it
        raise context.MissingAux(f"aux_missing: {e}") from e
    if "stats" in names:
        before = aux_layers.month_start(scene)
        layers["stats"] = aux_layers.load_stats(area, scene.relative_orbit, before)
        have = float((layers["stats"] > 0).all(axis=0)[valid].mean())
        if have < MIN_STATS:
            raise context.MissingAux(f"aux_missing: statistics on {have:.1%} of the valid pixels")
    x = make_input(pre, post, aux=layers, channels=channels)
    return probabilities(ort.InferenceSession(path), x, model["postprocess"])


def _map(area: Area, scene: Scene, mask_path: Path, model: dict) -> PassResult:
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
    if not valid.any():
        return _no_data(scene, "low_coverage", reference)

    # December belongs to the next year's season (ADR 0012)
    ctx = context.load(area, day.year + (day.month == 12))
    name, prob, failed = model["name"], None, None
    try:
        prob = _model_prob(model, area, scene, pre, post, valid)
    except (production.ModelMissing, context.MissingAux) as e:
        print(e)
        name = MODEL
        failed = "model_missing" if isinstance(e, production.ModelMissing) else "aux_missing"
    if prob is None:
        prob = one_hot(change_rule(pre, post, *load_thresholds()))
    cfg = None  # a rule, or a model that failed: configs/postprocess.toml, the baseline's rules
    if model["kind"] == "onnx" and not failed:
        cfg = model["postprocess"]
    mask = postprocess(prob, ctx, day, valid, cfg)
    # from the mask: a pixel the model gave NaN for is not covered either
    fraction = float((mask != CLASSES["nodata"]).mean())
    if not fraction:
        return _no_data(scene, "low_coverage", reference)
    km2 = {name: float((mask == code).sum()) * KM2_PER_PIXEL for name, code in CLASSES.items()}
    rule_iou = None
    if cfg is not None:  # a model made the map: how far is it from the rule?
        # the rule's mask as the rule would publish it, with its own post-processing
        rule = one_hot(change_rule(pre, post, *load_thresholds()))
        theirs = postprocess(rule, ctx, day, valid) == CLASSES["flood"]
        ours = mask == CLASSES["flood"]
        union = (ours | (theirs & (mask != CLASSES["nodata"]))).sum()
        if union:
            rule_iou = float((ours & theirs).sum() / union)
    low = "low_coverage" if fraction < MIN_COVERAGE else None
    disagrees = (
        "rule_disagreement"
        if rule_iou is not None and rule_iou < MIN_RULE_IOU and km2["flood"] > MIN_DISAGREE_KM2
        else None
    )
    reasons = tuple(r for r in (low, failed, disagrees) if r)
    return PassResult(
        scene_id=scene.id,
        reference_id=reference.id,
        status="low_confidence" if reasons else "ok",
        reasons=reasons,
        model=name,
        flood_km2=km2["flood"],
        seasonal_km2=km2["seasonal"],
        permanent_km2=km2["permanent"],
        valid_fraction=fraction,
        rule_iou=rule_iou,
        files={mask_path.name: _write_mask(mask_path, mask, area)},
    )


def run_pass(area: Area, scene: Scene, out: Path, model: dict) -> PassResult:
    """`model` is an entry in the form of models/production.json."""
    folder = out / scene.id
    folder.mkdir(parents=True, exist_ok=True)
    mask_path = folder / "mask.tif"
    record = folder / "pass.json"
    for old in (mask_path, record):  # a failed rerun must not leave the old result behind
        old.unlink(missing_ok=True)
    try:
        result = _map(area, scene, mask_path, model)
    except sentinel.ReadFailed as e:
        print(e)
        result = _no_data(scene, "read_failed")
    except context.MissingAux as e:  # without permanent water there is no honest map
        print(e)
        result = _no_data(scene, "aux_missing")
    if result.status == "no_data":
        result = replace(result, model=model["name"])
    tmp = record.with_suffix(".tmp")
    tmp.write_text(json.dumps(asdict(result), indent=1) + "\n", "utf-8", newline="\n")
    tmp.replace(record)
    return result
