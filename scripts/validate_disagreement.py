"""The two checks of ADR 0018 on the `rule_disagreement` flag. No vn_dev, no vn_test.

    uv run python scripts/validate_disagreement.py a --infer runs/val/infer --data runs/val/data
    uv run python scripts/validate_disagreement.py b --year 2023

The limits are those of the ADR, fixed before any run.
"""

import argparse
import json
import pickle
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np
import rasterio

from floodlens import context, pipeline, production, sentinel
from floodlens.baselines import change_rule, load_thresholds, otsu
from floodlens.infer import calibrate
from floodlens.pipeline import KM2_PER_PIXEL, MIN_DISAGREE_KM2, MIN_RULE_IOU, one_hot
from floodlens.postprocess import postprocess
from floodlens.preprocess import dequantize
from floodlens.types import CLASSES

FLOOD, NODATA = CLASSES["flood"], CLASSES["nodata"]
A_MIN_UNITS, A_MAX_FLAGGED, A_MIN_IOU = 15, 0.30, 0.3
B_MIN_SUSPECTS, B_MIN_FLAGGED, B_MAX_SLIP_KM2, B_MAX_CONFIRMED = 5, 0.80, 20.0, 0.3
SKIP = {("hue", 128), ("le-thuy", 55), ("quang-nam", 18)}  # 5-17% coverage


def verdict_a(units: list[dict]) -> dict:
    ok = [
        u
        for u in units
        if u["label_km2"] > MIN_DISAGREE_KM2
        and u["v2_km2"] > MIN_DISAGREE_KM2
        and u["label_iou"] >= A_MIN_IOU
    ]
    share = sum(u["flagged"] for u in ok) / len(ok) if ok else None
    passed = len(ok) >= A_MIN_UNITS and share is not None and share <= A_MAX_FLAGGED
    return {"units": len(ok), "flagged_share": share, "passed": passed}


def _suspect(r: dict) -> bool:
    return (
        r["unconfirmed_km2"] > MIN_DISAGREE_KM2
        and 1 - r["unconfirmed_km2"] / r["v2_km2"] < B_MAX_CONFIRMED
    )


def verdict_b(rows: list[dict]) -> dict:
    suspects = [r for r in rows if _suspect(r)]
    share = sum(r["flagged"] for r in suspects) / len(suspects) if suspects else None
    slips = [r for r in suspects if r["status"] == "ok"]
    passed = (
        len(suspects) >= B_MIN_SUSPECTS
        and share is not None
        and share >= B_MIN_FLAGGED
        and not any(r["unconfirmed_km2"] > B_MAX_SLIP_KM2 for r in slips)
    )
    return {
        "suspects": len(suspects),
        "flagged_share": share,
        "slips": len(slips),
        "passed": passed,
    }


def relative_orbit(product: str) -> int:
    offset = {"S1A": 73, "S1B": 27, "S1C": 172}[product[:3]]
    return (int(product.split("_")[6]) - offset) % 175 + 1


def _write(path: Path, body: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body, indent=1) + "\n", "utf-8", newline="\n")
    print(json.dumps({k: v for k, v in body.items() if k not in ("units", "passes")}, indent=1))


# --- A: val


def part_a(infer: Path, data_dir: Path, out: Path) -> None:
    import pyarrow.parquet as pq  # the data extra; only this part needs the catalog

    model = production.load()
    cfg = model["postprocess"]
    catalog = Path("runs/cache/geoid/tile_catalog.parquet")
    columns = ["event_id", "tile_id", "bbox_id", "s1_pre_products", "s1_post_products"]
    products = {
        f"{r['event_id']}-{r['tile_id']}-{r['bbox_id']}": r
        for r in pq.read_table(catalog, columns=columns).to_pylist()
    }
    sums: dict[tuple, np.ndarray] = defaultdict(lambda: np.zeros(6, "int64"))
    pairs: dict[tuple, bool] = {}
    thresholds = load_thresholds()
    with (
        np.load(infer / "prob" / "val.npz") as probs,
        np.load(infer / "aux" / "val.npz") as aux,
        np.load(data_dir / "val.npz") as tiles,
    ):
        # a run cut off (low memory) goes on from the last 50 tiles
        state = Path("runs/validate-a.part.pkl")
        names = sorted(probs.files)
        start = 0
        if state.exists():
            start, kept_sums, kept_pairs = pickle.loads(state.read_bytes())
            sums.update(kept_sums)
            pairs.update(kept_pairs)
        for i, name in enumerate(names[start:], start + 1):
            label, valid, slope, permanent, cropland = aux[name]
            valid = valid == 1
            ctx = context.Context(
                permanent=permanent == 1,
                cropland=cropland == 1,
                slope=np.where(slope == 255, 0, slope),  # unknown is not steep
                seasonal=np.broadcast_to(False, (9, *label.shape)),
            )
            prob = probs[name].astype("float32")
            prob = calibrate(prob / prob.sum(axis=0), cfg.get("temperature", 1))
            codes = tiles[name]
            pre, post = dequantize(codes[:2]), dequantize(codes[2:4])
            day = date(2000, 1, 1)  # no season rule on val, so the day does not matter
            ours = postprocess(prob, ctx, day, valid, cfg, seasonal_rule=False) == FLOOD
            rule = one_hot(change_rule(pre, post, *thresholds))
            theirs = postprocess(rule, ctx, day, valid, seasonal_rule=False) == FLOOD
            labelled = label != NODATA
            truth = label == FLOOD
            p = products[name]
            first, last = p["s1_pre_products"][0], p["s1_post_products"][0]
            key = (p["event_id"], last.split("_")[4][:8], relative_orbit(last))
            gap = date.fromisoformat(last.split("_")[4][:8]) - date.fromisoformat(
                first.split("_")[4][:8]
            )
            live = relative_orbit(first) == relative_orbit(last) and 12 <= gap.days <= 60
            pairs[key] = pairs.get(key, True) and live
            sums[key] += [
                (ours & theirs).sum(),
                (ours | theirs).sum(),
                ours.sum(),
                (truth & labelled).sum(),
                (ours & truth & labelled).sum(),
                ((ours | truth) & labelled).sum(),
            ]
            if i % 50 == 0:
                state.write_bytes(pickle.dumps((i, dict(sums), pairs)))
                print(f"{i}/{len(names)}", flush=True)

    units = []
    for key, (both, either, ours_px, truth_px, hit, union) in sorted(sums.items()):
        km2, iou = float(ours_px) * KM2_PER_PIXEL, float(both / either) if either else None
        units.append(
            {
                "unit": "|".join(map(str, key)),
                "v2_km2": km2,
                "label_km2": float(truth_px) * KM2_PER_PIXEL,
                "label_iou": float(hit / union) if union else 0.0,
                "rule_iou": iou,
                "flagged": iou is not None and iou < MIN_RULE_IOU and km2 > MIN_DISAGREE_KM2,
                "live_like": pairs[key],
            }
        )

    def share(among: list[dict]) -> dict:
        n = len(among)
        return {"units": n, "flagged_share": sum(u["flagged"] for u in among) / n if n else None}

    large = [u for u in units if u["v2_km2"] > MIN_DISAGREE_KM2]
    _write(
        out,
        {
            "model": model["sha256"],
            "result": verdict_a(units),
            "poor_maps": share([u for u in large if u["label_iou"] < A_MIN_IOU]),
            "live_like": share([u for u in large if u["live_like"]]),
            "units": units,
        },
    )


# --- B: four areas, dry autumn


def _mask(folder: Path) -> np.ndarray:
    with rasterio.open(folder / "mask.tif") as src:
        return src.read(1)


def part_b(years: list[int], work: Path, out: Path) -> None:
    import fetch_gfm

    model = production.load()
    real = context.load
    # no layers were built for these years: the static ones do not change, the season rule is off
    context.load = lambda area, year=None, config=None: real(area, 2025, config)
    rows, skipped = [], []
    for year in years:
        for name, area in sentinel.load_areas().items():
            start, end = date(year, 9, 1), date(year, 12, 19)
            for scene in sentinel.find_scenes(area, start, end):
                if (name, scene.relative_orbit) in SKIP:
                    continue
                r = pipeline.run_pass(area, scene, work, model)
                why, gfm = None, None
                if r.status == "no_data" or r.model != model["name"]:
                    why = ",".join(r.reasons)
                else:
                    try:
                        gfm = fetch_gfm.fetch(scene, area)[0]
                    except fetch_gfm.NoGfmItem as e:
                        why = str(e)
                if gfm is None:
                    skipped.append({"scene": scene.id, "why": why})
                    print(json.dumps(skipped[-1]), flush=True)
                    continue
                mask = _mask(work / scene.id)
                earlier = sentinel.find_scenes(area, *_before(scene))
                reference = next(s for s in earlier if s.id == r.reference_id)
                pre = sentinel.read_scene(reference, area)
                post = sentinel.read_scene(scene, area)
                judged = (gfm != NODATA) & (mask != NODATA) & (mask != CLASSES["permanent"])

                def km2(flood: np.ndarray, judged: np.ndarray = judged) -> float:
                    return float((flood & judged).sum()) * KM2_PER_PIXEL

                ours = mask == FLOOD
                rows.append(
                    {
                        "scene": scene.id,
                        "area": name,
                        "status": r.status,
                        "reasons": list(r.reasons),
                        "flagged": "rule_disagreement" in r.reasons,
                        "rule_iou": r.rule_iou,
                        "map_km2": r.flood_km2,
                        "v2_km2": km2(ours),
                        "unconfirmed_km2": km2(ours & (gfm != 1)),
                        "gfm_km2": km2(gfm == 1),
                        # these two before any post-processing
                        "change_rule_km2": km2(change_rule(pre, post, *load_thresholds())),
                        "otsu_km2": km2(otsu(post)),
                    }
                )
                print(json.dumps(rows[-1]), flush=True)
                _write(out, {"model": model["sha256"], "passes": rows, "skipped": skipped})
    confirmed = [r for r in rows if r["v2_km2"] > MIN_DISAGREE_KM2 and not _suspect(r)]
    _write(
        out,
        {
            "model": model["sha256"],
            "years": years,
            "result": verdict_b(rows),
            "gfm_confirmed": {
                "passes": len(confirmed),
                "flagged": sum(r["flagged"] for r in confirmed),
            },
            "passes": rows,
            "skipped": skipped,
        },
    )


def _before(scene: sentinel.Scene) -> tuple[date, date]:
    day = scene.acquired.date()
    return date.fromordinal(day.toordinal() - 60), day


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parts = parser.add_subparsers(dest="part", required=True)
    a = parts.add_parser("a")
    a.add_argument("--infer", type=Path, required=True)
    a.add_argument("--data", type=Path, required=True)
    b = parts.add_parser("b")
    b.add_argument("--year", type=int, nargs="+", default=[2023])
    b.add_argument("--work", type=Path, default=Path("runs/validate-0018"))
    for p in (a, b):
        p.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or Path(f"experiments/disagreement-{args.part}.json")
    if args.part == "a":
        part_a(args.infer, args.data, out)
    else:
        part_b(args.year, args.work, out)


if __name__ == "__main__":
    main()
