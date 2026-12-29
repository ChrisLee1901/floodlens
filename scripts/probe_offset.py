"""Criterion 1: Planetary Computer backscatter against GEOID-Flood's own, same pass, in dB.

    PYTHONPATH=kaggle/src uv run python scripts/probe_offset.py --model <fp32>.onnx

10 tiles of `vn_dev` and 10 of `vn_agree`, never `vn_test`. No label is used and nothing is scored.
On the `vn_dev` tiles it also compares the two "before" images (ours from pick_reference, GEOID's
own) and counts what the model calls flood on the four combinations of images.
"""

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from probe_rice import find_reference

import data
from floodlens import sentinel
from floodlens.infer import classify, predict
from floodlens.metrics import FLOOD
from floodlens.postprocess import load_config
from floodlens.preprocess import make_input, to_db
from floodlens.types import Area, Scene

SPLITS = ("vn_dev", "vn_agree")
PER_SPLIT = 10
OUT = Path("experiments/offset-pc-geoid.json")
CHANNELS = ("vv", "vh")


def unlock_agree() -> None:
    """Task 0.4 allows vn_agree here only; the notebooks keep their own list. vn_test stays out."""
    data.ALLOWED = SPLITS


def order(split: str) -> list[str]:
    """Tiles in SHA-256 order: the first PER_SPLIT readable ones are measured."""
    data._check([], split)
    names = [t for t, r in data._rows().items() if r["split"] == split]
    return sorted(names, key=lambda t: hashlib.sha256(t.encode()).hexdigest())


def item_ids(products: list[str]) -> set[str]:
    """GRD product names -> ids of the RTC items made from them (their tails differ)."""
    if len({p.split("_")[6] for p in products}) > 1:  # absolute orbit
        raise data.BadTile("mixes_passes")
    return {p.rsplit("_", 2)[0] + "_rtc" for p in products}


def db_difference(ours: np.ndarray, geoid: np.ndarray) -> list[np.ndarray]:
    """Per channel: ours - GEOID in dB on the pixels both have."""
    diff = to_db(ours) - to_db(geoid)
    return [d[np.isfinite(d)] for d in diff]


def summary(diff: np.ndarray) -> dict[str, float | int]:
    if not diff.size:
        raise data.BadTile("no pixel in common")
    q25, median, q75 = np.percentile(diff, [25, 50, 75])
    return {"median": float(median), "q25": float(q25), "q75": float(q75), "pixels": diff.size}


def _area(tile: str, epsg: int) -> Area:
    row = data._rows()[tile]
    west, south, east, north = (float(row[k]) for k in ("minx", "miny", "maxx", "maxy"))
    return Area(tile, tile, tile, (west, south, east, north), epsg)


def _cut(area: Area, transform: Any) -> tuple:
    """The tile inside the area grid: they share one 10 m lattice (as in data.dev_tile)."""
    x, y = ~sentinel.grid(area)[0] @ (transform.c, transform.f)
    col, line = round(x), round(y)
    if abs(x - col) > 0.01 or abs(y - line) > 0.01 or col < 0 or line < 0:
        raise data.BadTile("grid_mismatch")
    return (..., slice(line, line + data.SIZE), slice(col, col + data.SIZE))


def _same_pass(area: Area, products: list[str]) -> Scene:
    wanted = item_ids(products)
    day = datetime.strptime(products[0].split("_")[4][:8], "%Y%m%d").date()
    found = [s for s in sentinel.find_scenes(area, day, day) if wanted & set(s.items)]
    if not found:
        raise data.BadTile("not_in_catalog")
    return found[0]


def compare(tile: str) -> dict[str, Any]:
    """{image: (GEOID, ours)} plus what is needed to go on with the pair."""
    data._check([tile])
    out: dict[str, Any] = {}
    for image in ("pre", "post"):
        geoid, info = data._open(tile, f"s1rtc_{image}")
        area = _area(tile, info["crs"].to_epsg())
        cut = _cut(area, info["transform"])
        scene = _same_pass(area, json.loads(info["tags"]["SOURCE_PRODUCTS"]))
        out[image] = {"geoid": geoid, "ours": sentinel.read_scene(scene, area)[cut], "scene": scene}
    return out | {"area": area, "cut": cut}


def before_images(got: dict[str, Any], model: Any, limit: float) -> dict[str, Any]:
    """Our reference against GEOID's "before", and flood pixels per combination of images."""
    reference = find_reference(got["post"]["scene"], got["area"])
    ours = sentinel.read_scene(reference, got["area"])[got["cut"]]
    pre = {"ours": ours, "geoid": got["pre"]["geoid"]}
    post = {k: got["post"][k] for k in ("ours", "geoid")}
    everywhere = np.concatenate([*pre.values(), *post.values()])
    valid = (np.isfinite(everywhere) & (everywhere > 0)).all(axis=0)
    maps = {
        f"pre_{a}+post_{b}": (classify(predict(model, make_input(p, q)), limit) == FLOOD) & valid
        for a, p in pre.items()
        for b, q in post.items()
    }
    pairs = [
        dict(zip(CHANNELS, map(summary, db_difference(ours, pre["geoid"])), strict=True)),
        {k: float((im[1][valid] < sentinel.DARK_VH).mean()) for k, im in pre.items()},
    ]
    return {
        "reference": reference.id,
        "geoid_before": got["pre"]["scene"].id,
        "reference_minus_geoid_before_db": pairs[0],
        "dark_share_before": pairs[1],
        "valid_pixels": int(valid.sum()),
        "flood_pixels": {k: int(m.sum()) for k, m in maps.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    unlock_agree()
    model, limit = ort.InferenceSession(args.model), load_config()["flood_threshold"]
    data.log_dev("Task 0.4 criterion 1: backscatter offset on 10 tiles, no label, no score")
    tiles: dict[str, dict] = {}
    skipped: dict[str, str] = {}
    pixels: dict[tuple[str, str, str], list[np.ndarray]] = {}
    for split in SPLITS:
        done = 0
        candidates = order(split)[: PER_SPLIT + 6]  # some spares: a few tiles cannot be read
        data.download(candidates)
        for tile in candidates:
            if done == PER_SPLIT:
                break
            try:
                got = compare(tile)
                diffs = {i: db_difference(got[i]["ours"], got[i]["geoid"]) for i in ("pre", "post")}
                row: dict[str, Any] = {"split": split}
                for image, by in diffs.items():
                    row[image] = {"scene": got[image]["scene"].id}
                    row[image] |= dict(zip(CHANNELS, map(summary, by), strict=True))
                if split == "vn_dev":
                    row["before"] = before_images(got, model, limit)
            except data.BadTile as e:  # a failed read stops the run: rerun it, reads are cached
                skipped[tile] = str(e)
                continue
            for image, by in diffs.items():
                for channel, d in zip(CHANNELS, by, strict=True):
                    pixels.setdefault((split, image, channel), []).append(d)
            tiles[tile] = row
            done += 1
            print(tile, json.dumps(row), flush=True)
        if done < PER_SPLIT:
            raise RuntimeError(f"only {done} readable {split} tiles: {skipped}")

    def pool(splits: tuple[str, ...], images: tuple[str, ...]) -> dict:
        return {
            c: summary(np.concatenate([d for s in splits for i in images for d in pixels[s, i, c]]))
            for c in CHANNELS
        }

    both = ("pre", "post")
    result = {
        "at": f"{datetime.now(UTC):%Y-%m-%dT%H:%M:%SZ}",
        "unit": "dB, Planetary Computer minus GEOID s1rtc, same pass, per pixel",
        "tiles_measured": len(tiles),
        "skipped": skipped,
        "pooled": pool(SPLITS, both),
        "by_image": {i: pool(SPLITS, (i,)) for i in both},
        "by_split": {s: pool((s,), both) for s in SPLITS},
        "tiles": tiles,
    }
    args.out.write_text(json.dumps(result, indent=1) + "\n", "utf-8", newline="\n")
    print(json.dumps({k: v for k, v in result.items() if k != "tiles"}, indent=1))


if __name__ == "__main__":
    main()
