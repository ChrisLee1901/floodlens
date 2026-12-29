"""Build the training tiles (CPU notebook) and the only way to open them.

GEOID-Flood tiles for `train` and `val`; for `vn_dev` GEOID labels with the Planetary Computer
pair that a live run would use. `vn_test` cannot be selected, downloaded, read or loaded here.
"""

import csv
import hashlib
import json
import subprocess
import time
import urllib.request
import zipfile
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

import fetch_gfm
import numpy as np
import rasterio
from rasterio.errors import RasterioError
from session import COMMIT, INPUT, ON_KAGGLE, Session, work_dir

from floodlens import sentinel
from floodlens.baselines import darkened, smooth_vh_db
from floodlens.metrics import confusion, flood_iou
from floodlens.preprocess import dequantize, quantize
from floodlens.types import CLASSES, Area

ALLOWED = ("train", "val", "vn_dev")  # never add vn_test: it is locked until Task 3.2
SPLITS = Path("data/splits.csv")
DEV_LOG = INPUT.parent / "working/dev_uses.csv" if ON_KAGGLE else Path("experiments/dev_uses.csv")
GEOID = Path("/tmp/geoid") if ON_KAGGLE else Path("runs/cache/geoid")
REVISION = "5952ee373f64fdb2a8f45705d78e78d44a62afcd"  # GEOID-Flood v1.1
GET_DATA = f"https://huggingface.co/datasets/links-ads/geoid-flood/resolve/{REVISION}/get_data.py"
GET_DATA_SHA256 = "bd42a1c844a6aedfb494dcbb12ebf196b8dcc134a105869965916ace4373f839"
SIZE = 1024
IGNORE = CLASSES["nodata"]
BANDS = ("pre_vv", "pre_vh", "post_vv", "post_vh", "label")
# vn_dev also keeps GEOID's own pair (a side column only) and the GFM layer (255 = not judged)
DEV_BANDS = (*BANDS, "geoid_pre_vv", "geoid_pre_vh", "geoid_post_vv", "geoid_post_vh", "gfm")
DEV_PAIRS: dict[str, tuple[str, str]] = {}  # tile -> (post, reference) scene ids


class BadTile(Exception):
    """The tile cannot be used; the message is the reason in data_report.json."""


# --- which tiles may be touched


def _rows() -> dict[str, dict[str, str]]:
    """Rows of the allowed splits only, so a locked tile is unknown to everything below."""
    with SPLITS.open(encoding="utf-8", newline="") as f:
        return {r["tile"]: r for r in csv.DictReader(f) if r["split"] in ALLOWED}


def _check(tiles: Iterable[str], *splits: str) -> None:
    rows = _rows()
    if not set(splits) <= set(ALLOWED):
        raise PermissionError(f"locked or unknown split: {splits}")
    if bad := [t for t in tiles if t not in rows or rows[t]["split"] not in (splits or ALLOWED)]:
        raise PermissionError(f"tiles outside {splits or ALLOWED}: {bad[:5]}")


def split_tiles(split: str, n: int | None = None) -> list[str]:
    """The first n tiles of a split: by `rank` for train and val, file order for vn_dev."""
    _check([], split)
    rows = [r for r in _rows().values() if r["split"] == split]
    if split != "vn_dev":
        rows.sort(key=lambda r: int(r["rank"]))
    return [r["tile"] for r in rows[:n]]


def log_dev(purpose: str | None) -> None:
    """One line per opening of vn_dev; scripts/kaggle_run.py copies it into the repo."""
    if not purpose:
        raise ValueError("opening vn_dev needs a purpose, it is written to the log")
    DEV_LOG.parent.mkdir(parents=True, exist_ok=True)
    new = not DEV_LOG.exists()
    with DEV_LOG.open("a", encoding="utf-8", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        if new:
            out.writerow(["opened_at", "commit", "purpose"])
        out.writerow([f"{datetime.now(UTC):%Y-%m-%dT%H:%M:%SZ}", COMMIT, purpose])


# --- storage: <split>.npz, one uint8 array (bands, H, W) per tile


def write_split(split: str, tiles: dict[str, np.ndarray], folder: Path) -> None:
    _check(tiles, split)
    path = folder / f"{split}.npz"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for name, array in tiles.items():
            with z.open(f"{name}.npy", "w") as f:
                np.lib.format.write_array(f, array)


def load_split(split: str, folder: Path, purpose: str | None = None) -> dict[str, np.ndarray]:
    _check([], split)
    if split == "vn_dev":
        log_dev(purpose)
    with np.load(folder / f"{split}.npz") as z:
        _check(z.files, split)
        return {name: z[name] for name in z.files}


# --- reading


def download(tiles: list[str]) -> None:
    """GEOID-Flood's own get_data.py: byte ranges of the wanted tiles, SHA-256 checked."""
    _check(tiles)
    GEOID.mkdir(parents=True, exist_ok=True)
    script = GEOID / "get_data.py"
    with urllib.request.urlopen(GET_DATA, timeout=60) as r:
        source = r.read()
    if hashlib.sha256(source).hexdigest() != GET_DATA_SHA256:
        raise RuntimeError("get_data.py differs from the pinned copy")
    script.write_bytes(source)
    # an environment of its own: it needs a newer huggingface_hub than Kaggle's
    tools = ["huggingface_hub==1.33.0", "httpx", "tqdm"]
    cmd = ["uv", "run", "--no-project", *(a for t in tools for a in ("--with", t))]
    cmd += ["python", "-I", str(script), "--dest", str(GEOID), "--tree", "geoid-flood"]
    cmd += ["--revision", REVISION, "--workers", "16"]
    cmd += ["--layer", "s1rtc", "label", "validity", "--tile", *tiles]
    # anonymous Hugging Face access allows 3,000 requests per 5 minutes, about what one full
    # selection needs; each attempt skips the files it already has
    for wait in (300, 300, 300, 300, None):
        if subprocess.run(cmd).returncode == 0:
            return
        if wait:
            print(f"download incomplete, trying again in {wait} s", flush=True)
            time.sleep(wait)
    raise RuntimeError("GEOID-Flood download still incomplete after 5 attempts")


def _open(tile: str, layer: str) -> tuple[np.ndarray, dict]:
    folder = GEOID / "geoid-flood" / tile.rsplit("-", 1)[0] / layer.split("_")[0]
    found = [*folder.glob(f"{tile}_{layer}.tif"), *folder.glob(f"{tile}_{layer}_*.tif")]
    if len(found) != 1:
        raise BadTile(f"{layer}: {'missing' if not found else 'several files'}")
    with rasterio.open(found[0]) as f:
        array = f.read()
        info = {"crs": f.crs, "transform": f.transform, "tags": f.tags()}
    if array.shape[1:] != (SIZE, SIZE):
        raise BadTile(f"{layer}: shape {array.shape}")
    return array, info


def read_geoid(tile: str) -> np.ndarray:
    """(5, H, W) in BANDS order; the label is 255 where either image is missing."""
    _check([tile])
    label, validity = _open(tile, "label")[0][0], _open(tile, "validity")[0][0]
    images = np.concatenate([_open(tile, "s1rtc_pre")[0], _open(tile, "s1rtc_post")[0]])
    codes = quantize(images)
    label = np.where((validity == 1) & (codes > 0).all(axis=0), label, IGNORE).astype("uint8")
    if (label == IGNORE).all():
        raise BadTile("no labelled pixel with both images")
    return np.concatenate([codes, label[None]])


def dev_tile(tile: str) -> np.ndarray:
    """(10, H, W) in DEV_BANDS order: the live-run pair, read from Planetary Computer."""
    _check([tile], "vn_dev")
    geoid = read_geoid(tile)
    info = _open(tile, "s1rtc_post")[1]
    label, validity = _open(tile, "label")[0][0], _open(tile, "validity")[0][0]
    label = np.where(validity == 1, label, IGNORE).astype("uint8")

    row = _rows()[tile]
    west, south, east, north = (float(row[k]) for k in ("minx", "miny", "maxx", "maxy"))
    area = Area(tile, tile, tile, (west, south, east, north), info["crs"].to_epsg())
    # GRD product name -> id of the RTC item made from it: the tail differs
    products = json.loads(info["tags"]["SOURCE_PRODUCTS"])
    if len({p.split("_")[6] for p in products}) > 1:  # absolute orbit
        raise BadTile("post_mixes_passes")
    wanted = {p.rsplit("_", 2)[0] + "_rtc" for p in products}
    day = datetime.strptime(products[0].split("_")[4][:8], "%Y%m%d").date()
    scenes = sentinel.find_scenes(area, day - timedelta(days=60), day)
    post = next((s for s in scenes if wanted & set(s.items)), None)
    if post is None:
        raise BadTile("post_not_in_catalog")
    # a slice missing from the catalog is a gap: code 0, scored by no method (ADR 0008)
    reference = sentinel.pick_reference(post, scenes, area)
    if reference is None:
        raise BadTile("no_reference")

    # the area grid contains the tile and shares its 10 m lattice: cut the tile out
    transform = sentinel.grid(area)[0]
    x, y = ~transform @ (info["transform"].c, info["transform"].f)
    col, line = round(x), round(y)
    if abs(x - col) > 0.01 or abs(y - line) > 0.01 or col < 0 or line < 0:
        raise BadTile("grid_mismatch")
    cut = (..., slice(line, line + SIZE), slice(col, col + SIZE))
    pair = [quantize(sentinel.read_scene(s, area)[cut]) for s in (reference, post)]
    try:
        gfm = fetch_gfm.fetch(post, area)[0][cut]
    except fetch_gfm.NoGfmItem as e:
        print(f"{tile}: no GFM layer ({e})")
        gfm = np.full((SIZE, SIZE), IGNORE, "uint8")
    if not (label != IGNORE)[(np.concatenate(pair) > 0).all(axis=0)].any():
        raise BadTile("no labelled pixel with both images")
    DEV_PAIRS[tile] = (post.id, reference.id)
    return np.concatenate([*pair, label[None], geoid[:4], gfm[None]])


def read_all(
    tiles: list[str], read: Callable[[str], np.ndarray], workers: int = 4
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """(good tiles in order, {broken tile: reason})."""

    def one(tile: str) -> np.ndarray | str:
        try:
            return read(tile)
        except (BadTile, sentinel.ReadFailed, RasterioError, KeyError, ValueError) as e:
            return f"{type(e).__name__}: {e}"

    with ThreadPoolExecutor(workers) as pool:
        got = dict(zip(tiles, pool.map(one, tiles), strict=True))
    good = {t: a for t, a in got.items() if isinstance(a, np.ndarray)}
    return good, {t: a for t, a in got.items() if isinstance(a, str)}


# --- the official change_rule baseline


def sweep(tiles: dict[str, np.ndarray]) -> list[dict[str, float]]:
    """Pooled flood IoU on `val` for every threshold pair."""
    total: dict[tuple[int, int], np.ndarray] = {}
    for tile in tiles.values():
        linear = dequantize(tile[:4])
        before, after = smooth_vh_db(linear[:2]), smooth_vh_db(linear[2:])
        for vh_max in range(-23, -14):
            for drop_min in range(1, 7):
                pred = darkened(before, after, vh_max, drop_min) * CLASSES["flood"]
                key = (vh_max, drop_min)
                total[key] = total.get(key, 0) + confusion(pred, tile[4])
    return [
        {"vh_max": v, "drop_min": d, "flood_iou": flood_iou(c) or 0.0}
        for (v, d), c in total.items()
    ]


def best(table: list[dict[str, float]]) -> dict[str, float]:
    """Highest IoU; ties go to the darker, then the larger drop."""
    return max(table, key=lambda r: (r["flood_iou"], -r["vh_max"], r["drop_min"]))


def baseline_toml(row: dict[str, float], n_tiles: int) -> str:
    return (
        "# Official change_rule baseline, thresholds in dB. Written by kaggle/src/data.py from a\n"
        f"# sweep on {n_tiles} `val` tiles (pooled flood IoU {row['flood_iou']:.4f}); "
        "do not edit by hand.\n"
        f"[change_rule]\nvh_max = {row['vh_max']}\ndrop_min = {row['drop_min']}\n"
    )


def _csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, rows[0], lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def main(
    work: Path | None = None, n_train: int = 500, n_val: int = 100, n_dev: int | None = None
) -> dict:
    work = work or work_dir("data")
    work.mkdir(parents=True, exist_ok=True)
    session = Session(work, "data")
    names = {"train": n_train, "val": n_val, "vn_dev": n_dev}
    names = {split: split_tiles(split, n) for split, n in names.items()}
    log_dev("build the vn_dev tiles in the data notebook, no score computed")
    download([t for tiles in names.values() for t in tiles])
    print(f"download finished after {session.elapsed():.0f} s")

    report: dict = {"commit": COMMIT, "geoid_revision": REVISION, "splits": {}}
    report["splits_sha256"] = hashlib.sha256(SPLITS.read_bytes()).hexdigest()
    for split, wanted in names.items():
        good, broken = read_all(wanted, dev_tile if split == "vn_dev" else read_geoid)
        if network := [t for t, why in broken.items() if why.startswith("ReadFailed")]:
            time.sleep(60)
            again, still = read_all(network, dev_tile, workers=1)
            if lost := {t: why for t, why in still.items() if why.startswith("ReadFailed")}:
                raise RuntimeError(f"network errors, run this notebook again: {lost}")
            broken = {t: why for t, why in broken.items() if t not in network} | still
            good = {t: (good | again)[t] for t in wanted if t in good or t in again}
        write_split(split, good, work)
        labels = [np.bincount(a[4].ravel(), minlength=256) for a in good.values()]
        pixels = np.sum(labels, axis=0) if labels else np.zeros(256, int)
        report["splits"][split] = {
            "wanted": len(wanted),
            "tiles": len(good),
            "broken": broken,
            "label_pixels": {k: int(pixels[v]) for k, v in CLASSES.items() if k != "seasonal"},
        }
        print(f"{split}: {len(good)}/{len(wanted)} tiles, broken {broken}, "
              f"{session.elapsed():.0f} s")  # fmt: skip
        if split == "val":
            table = sweep(good)
            _csv(work / "sweep.csv", table)
            (work / "baseline.toml").write_text(baseline_toml(best(table), len(good)), "utf-8")
            print("change_rule:", best(table))
        if split == "vn_dev":
            report["vn_dev_pairs"] = DEV_PAIRS
            gfm = [t for t, a in good.items() if (a[9] != IGNORE).any()]
            report["vn_dev_with_gfm"] = len(gfm)
    report["hours"] = round(session.elapsed() / 3600, 3)
    text = json.dumps(report, indent=1)
    (work / "data_report.json").write_text(text, "utf-8")
    session.write(finished=True)
    return json.loads(text)


if __name__ == "__main__":
    main()
