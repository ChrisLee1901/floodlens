"""Build the training tiles (CPU notebook) and the only way to open them.

Labels are GEOID-Flood's, pixels are Planetary Computer's, as in a live run (ADR 0010): GEOID's own
two passes for `train` and `val`, the pair a live run would pick for `vn_dev`.
`train_extra` is the 3,000 more tiles of E1, a build of its own (FLOODLENS_PART=extra): `data` is
never built again.
`dry_train` (ADR 0011) is every allowed window of the locked dry passes, labelled by floodlens.dry.
`vn_test` cannot be selected, downloaded, read or loaded here.
"""

import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import threading
import time
import urllib.request
import zipfile
from collections import Counter
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta
from functools import cache, partial
from pathlib import Path

import fetch_gfm
import numpy as np
import pyarrow.parquet as pq
import rasterio
from rasterio.errors import RasterioError
from session import COMMIT, INPUT, ON_KAGGLE, STOP, Session, find, session_age, work_dir

from floodlens import context, dry, sentinel
from floodlens.baselines import darkened, smooth_vh_db
from floodlens.metrics import confusion, flood_iou
from floodlens.preprocess import dequantize, quantize
from floodlens.types import CLASSES, Area, Scene

# never add vn_test: it is locked until Task 3.2
ALLOWED = ("train", "train_extra", "val", "vn_dev")
SPLITS = Path("data/splits.csv")
SPLITS_EXTRA = Path("data/splits_extra.csv")  # train_extra only
DRY_PASSES = Path("data/dry_passes.csv")
DEV_LOG = INPUT.parent / "working/dev_uses.csv" if ON_KAGGLE else Path("experiments/dev_uses.csv")
GEOID = Path("/tmp/geoid") if ON_KAGGLE else Path("runs/cache/geoid")
REVISION = "5952ee373f64fdb2a8f45705d78e78d44a62afcd"  # GEOID-Flood v1.1
HUB = f"https://huggingface.co/datasets/links-ads/geoid-flood/resolve/{REVISION}"
GET_DATA = f"{HUB}/get_data.py"
GET_DATA_SHA256 = "bd42a1c844a6aedfb494dcbb12ebf196b8dcc134a105869965916ace4373f839"
CATALOG = f"{HUB}/geoid-flood/tile_catalog.parquet"
CATALOG_SHA256 = "8599287a1a8cffc73014938a72698acd360414e47fbc54cdaa953b4ce3ab0e6d"
WORKERS = 8  # tiles read at once
CHUNK = 64  # tiles between two looks at the clock
WAITS = (60, 300, 300, 300)  # seconds before reading the tiles with network errors again
LAST_READ = STOP - 30 * 60  # leaves time to write the output; the next session goes on
SIZE = 1024
MAX_OUTPUT = 19e9  # bytes of .npz; Kaggle keeps 20 GB of output
# not vn_dev: only its logged load_split reads it
UNPACKED = ("train", "val", "dry_train", "train_extra")
IGNORE = CLASSES["nodata"]
BANDS = ("pre_vv", "pre_vh", "post_vv", "post_vh", "label")
# vn_dev also keeps GEOID's own pair (a side column only) and the GFM layer (255 = not judged)
DEV_BANDS = (*BANDS, "geoid_pre_vv", "geoid_pre_vh", "geoid_post_vv", "geoid_post_vh", "gfm")
DEV_PAIRS: dict[str, tuple[str, str]] = {}  # tile -> (post, reference) scene ids
DRY_PAIRS: dict[str, str] = {}  # dry_train pass -> reference scene id


class BadTile(Exception):
    """The tile cannot be used; the message is the reason in data_report.json."""


# --- which tiles may be touched


def _rows() -> dict[str, dict[str, str]]:
    """Rows of the allowed splits only, so a locked tile is unknown to everything below."""
    rows = {}
    for path in (SPLITS, SPLITS_EXTRA):
        with path.open(encoding="utf-8", newline="") as f:
            rows |= {r["tile"]: r for r in csv.DictReader(f) if r["split"] in ALLOWED}
    return rows


def _dry_passes() -> dict[str, dry.DryPass]:
    return dry.train_passes(DRY_PASSES, SPLITS)


def _check(tiles: Iterable[str], *splits: str) -> None:
    if splits == ("dry_train",):  # not in splits.csv: the allowed windows are the list
        known = {n for p in _dry_passes().values() for n in p.names}
        if bad := [t for t in tiles if t not in known]:
            raise PermissionError(f"tiles outside dry_train: {bad[:5]}")
        return
    rows = _rows()
    if not set(splits) <= set(ALLOWED):
        raise PermissionError(f"locked or unknown split: {splits}")
    if bad := [t for t in tiles if t not in rows or rows[t]["split"] not in (splits or ALLOWED)]:
        raise PermissionError(f"tiles outside {splits or ALLOWED}: {bad[:5]}")


def split_tiles(split: str, n: int | None = None) -> list[str]:
    """The first n tiles of a split: by `rank`, file order for vn_dev."""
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
    """Add tiles to <split>.npz, which is made if absent."""
    _check(tiles, split)
    path = folder / f"{split}.npz"
    with zipfile.ZipFile(path, "a", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        if twice := {f"{n}.npy" for n in tiles} & set(z.namelist()):
            raise ValueError(f"tiles twice in {path.name}: {sorted(twice)[:5]}")
        for name, array in tiles.items():
            with z.open(f"{name}.npy", "w") as f:
                np.lib.format.write_array(f, array)
    if (size := sum(p.stat().st_size for p in folder.glob("*.npz"))) > MAX_OUTPUT:
        raise RuntimeError(
            f"{size / 1e9:.1f} GB of tiles is over the {MAX_OUTPUT / 1e9:g} GB limit"
        )


def _read_into(out: np.ndarray, path: Path, index: dict[str, int]) -> None:
    """out[index[name]] = tile `name` of the npz at `path`, four at a time (zlib frees the GIL)."""
    local, handles = threading.local(), []

    def one(name: str) -> None:
        if not hasattr(local, "z"):  # a handle per thread
            local.z = np.load(path)
            handles.append(local.z)
        out[index[name]] = local.z[name]

    try:
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(one, index))
    finally:
        for z in handles:
            z.close()


def unpack(src: Path | list[Path], dst: Path) -> None:
    """One array file per split under `dst`, for load_split to memory-map.

    All tiles are about 17 GB: the training processes share the pages instead of each holding them.
    A list is the parts of one layer: a split joins those that have it, and may be in none.
    """
    dst.mkdir(parents=True, exist_ok=True)
    for split in UNPACKED:
        target = dst / f"{split}.npy"
        if target.exists():
            continue
        if isinstance(src, list):
            paths = [p for p in (folder / f"{split}.npz" for folder in src) if p.exists()]
        elif split == "train_extra":  # only ever in a list: `data` has none
            continue
        else:
            paths = [src / f"{split}.npz"]
        held, shape = {}, ()
        for path in paths:
            with np.load(path) as z:
                held[path] = z.files
                if z.files:
                    shape = z[z.files[0]].shape
        names = sorted(n for own in held.values() for n in own)
        _check(names, split)
        if len(set(names)) != len(names):
            raise ValueError(f"tiles of {split} in two sources: {paths}")
        if not names:
            continue
        shape = (len(names), *shape)
        need, free = math.prod(shape), shutil.disk_usage(dst).free
        print(f"unpack {split}: {need / 1e9:.1f} GB, {free / 1e9:.1f} GB free", flush=True)
        if need > free:
            raise RuntimeError(f"not enough free space in {dst} to unpack {split}")
        part = dst / f"{split}.part"
        out = np.lib.format.open_memmap(part, "w+", np.uint8, shape)
        index = {n: i for i, n in enumerate(names)}
        for path, own in held.items():
            _read_into(out, path, {n: index[n] for n in own})
        out.flush()
        del out  # close the map before the rename
        (dst / f"{split}.json").write_text(json.dumps(names), "utf-8")
        part.replace(target)  # only a complete split has this name


def load_split(split: str, folder: Path, purpose: str | None = None) -> dict[str, np.ndarray]:
    """{tile: array} in name order. From an `unpack`ed folder the arrays are read-only maps."""
    _check([], split)
    if split == "vn_dev":
        log_dev(purpose)
    if (path := folder / f"{split}.npy").exists():
        names = json.loads((folder / f"{split}.json").read_text("utf-8"))
        _check(names, split)
        # one map for the whole split: a map per tile would run out of file handles
        return dict(zip(names, map(np.asarray, np.load(path, mmap_mode="r")), strict=True))
    with np.load(folder / f"{split}.npz") as z:
        _check(z.files, split)
        return {name: z[name] for name in sorted(z.files)}


def stored_names(split: str, folder: Path) -> set[str]:
    """Names of the tiles in <split>.npz, none without the file; no array is read."""
    if split not in UNPACKED:  # vn_dev only opens through its logged load_split
        raise PermissionError(f"locked or unknown split: {split}")
    path = folder / f"{split}.npz"
    if not path.exists():
        return set()
    with zipfile.ZipFile(path) as z:
        names = {n.removesuffix(".npy") for n in z.namelist()}
    _check(names, split)
    return names


def stored_valid(split: str, folder: Path, names: list[str]) -> dict[str, np.ndarray]:
    """{tile: (H, W) bool} for those of `names` that are stored: pixels with both S1 images.

    One stored tile in memory at a time.
    """
    have = stored_names(split, folder) & set(names)
    if not have:
        return {}
    with np.load(folder / f"{split}.npz") as z:
        return {n: (z[n][:4] > 0).all(axis=0) for n in sorted(have)}


# --- reading


def fetch(url: str, sha256: str) -> bytes:
    def get() -> bytes:
        with urllib.request.urlopen(url, timeout=120) as r:
            return r.read()

    body = sentinel._retry(get)
    if hashlib.sha256(body).hexdigest() != sha256:
        raise RuntimeError(f"{url} differs from the pinned SHA-256")
    return body


def download(tiles: list[str], layers: tuple[str, ...] = ("s1rtc", "label", "validity")) -> None:
    """GEOID-Flood's own get_data.py: byte ranges of the wanted tiles, SHA-256 checked."""
    _check(tiles)
    GEOID.mkdir(parents=True, exist_ok=True)
    script = GEOID / "get_data.py"
    script.write_bytes(fetch(GET_DATA, GET_DATA_SHA256))
    # an environment of its own: it needs a newer huggingface_hub than Kaggle's
    tools = ["huggingface_hub==1.33.0", "httpx", "tqdm"]
    cmd = ["uv", "run", "--no-project", *(a for t in tools for a in ("--with", t))]
    cmd += ["python", "-I", str(script), "--dest", str(GEOID), "--tree", "geoid-flood"]
    cmd += ["--revision", REVISION, "--workers", "16"]
    cmd += ["--layer", *layers, "--tile", *tiles]
    # anonymous Hugging Face access allows 3,000 requests per 5 minutes; each attempt skips the
    # files it already has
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


@cache
def _catalog() -> dict[str, dict[str, list[str]]]:
    """tile -> {"pre", "post"}: the GRD products GEOID made its two images from."""
    path = GEOID / "tile_catalog.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(fetch(CATALOG, CATALOG_SHA256))
    names = ["event_id", "tile_id", "bbox_id", "s1_pre_products", "s1_post_products"]
    return {
        f"{r['event_id']}-{r['tile_id']}-{r['bbox_id']}": {
            "pre": r["s1_pre_products"],
            "post": r["s1_post_products"],
        }
        for r in pq.read_table(path, columns=names).to_pylist()
    }


def _place(tile: str) -> tuple[np.ndarray, Area, tuple]:
    """(label, area, cut): the label is 255 where GEOID did not map; image[cut] fits it."""
    (label, info), (validity, _) = _open(tile, "label"), _open(tile, "validity")
    label = np.where(validity[0] == 1, label[0], IGNORE).astype("uint8")
    row = _rows()[tile]
    west, south, east, north = (float(row[k]) for k in ("minx", "miny", "maxx", "maxy"))
    area = Area(tile, tile, tile, (west, south, east, north), info["crs"].to_epsg())
    # the area grid contains the tile and shares its 10 m lattice: cut the tile out
    x, y = ~sentinel.grid(area)[0] @ (info["transform"].c, info["transform"].f)
    col, line = round(x), round(y)
    if abs(x - col) > 0.01 or abs(y - line) > 0.01 or col < 0 or line < 0:
        raise BadTile("grid_mismatch")
    return label, area, (..., slice(line, line + SIZE), slice(col, col + SIZE))


def _day(product: str) -> date:
    return datetime.strptime(product.split("_")[4][:8], "%Y%m%d").date()


def _same_pass(area: Area, image: str, back: int = 0) -> tuple[Scene, list[Scene]]:
    """The Planetary Computer pass of GEOID's image, and all passes from `back` days before."""
    products = _catalog()[area.id][image]
    if len({p.split("_")[6] for p in products}) > 1:  # absolute orbit
        raise BadTile(f"{image}_mixes_passes")
    # GRD product name -> id of the RTC item made from it: the tail differs
    wanted = {p.rsplit("_", 2)[0] + "_rtc" for p in products}
    days = [_day(p) for p in products]  # a pass can run over midnight
    scenes = sentinel.find_scenes(area, min(days) - timedelta(days=back), max(days))
    # a slice missing from the catalog is a gap: code 0, scored by no method (ADR 0008)
    if found := next((s for s in scenes if wanted & set(s.items)), None):
        return found, scenes
    raise BadTile(f"{image}_not_in_catalog")


def _read_pair(pre: Scene, post: Scene, area: Area, cut: tuple, label: np.ndarray) -> np.ndarray:
    """(4, H, W) codes of both passes on the tile."""
    pair = np.concatenate([quantize(sentinel.read_scene(s, area)[cut]) for s in (pre, post)])
    if not ((label != IGNORE) & (pair > 0).all(axis=0)).any():
        raise BadTile("no labelled pixel with both images")
    return pair


def _forget(tile: str) -> None:
    """Drop the cached reads of a finished tile: thousands of them would fill Kaggle's disk."""
    if ON_KAGGLE:
        for path in sentinel.CACHE.glob(f"{tile}_*"):
            path.unlink()


def _stack(pair: np.ndarray, label: np.ndarray) -> np.ndarray:
    """A stored tile in BANDS order; pixels without both images are not labelled."""
    label = np.where((pair > 0).all(axis=0), label, IGNORE).astype("uint8")
    return np.concatenate([pair, label[None]])


def pc_tile(tile: str) -> np.ndarray:
    """(5, H, W) in BANDS order: GEOID's own two passes, read from Planetary Computer."""
    _check([tile], "train", "train_extra", "val")
    label, area, cut = _place(tile)
    pre, post = (_same_pass(area, image)[0] for image in ("pre", "post"))
    pair = _read_pair(pre, post, area, cut, label)
    _forget(tile)
    return _stack(pair, label)


def dev_tile(tile: str) -> np.ndarray:
    """(10, H, W) in DEV_BANDS order: the live-run pair, read from Planetary Computer."""
    _check([tile], "vn_dev")
    label, area, cut = _place(tile)
    post, scenes = _same_pass(area, "post", back=60)
    reference = sentinel.pick_reference(post, scenes, area)
    if reference is None:
        raise BadTile("no_reference")
    pair = _read_pair(reference, post, area, cut, label)
    geoid = [quantize(_open(tile, f"s1rtc_{image}")[0]) for image in ("pre", "post")]
    try:
        gfm = fetch_gfm.fetch(post, area)[0][cut]
    except fetch_gfm.NoGfmItem as e:
        print(f"{tile}: no GFM layer ({e})")
        gfm = np.full((SIZE, SIZE), IGNORE, "uint8")
    DEV_PAIRS[tile] = (post.id, reference.id)
    _forget(tile)
    return np.concatenate([pair, label[None], *geoid, gfm[None]])


def dry_pass(pass_id: str) -> np.ndarray:
    """(windows, 5, H, W): the dry_train tiles of one pass, in the order of its `names`."""
    p = _dry_passes()[pass_id]
    area, post = p.area, p.scene
    day = post.acquired.date()
    scenes = sentinel.find_scenes(area, day - timedelta(days=60), day)
    reference = sentinel.pick_reference(post, scenes, area)
    if reference is None:
        raise BadTile("no_reference")
    try:
        flood, footprint = fetch_gfm.fetch(post, area)
    except fetch_gfm.NoGfmItem as e:  # it had one when the date was locked: ask again
        raise sentinel.ReadFailed(str(e)) from e
    if footprint.mean() < p.gfm_footprint_share - 0.001:  # one of GFM's tiles did not come
        sentinel._cache_path(post, area, "gfm.npz", *fetch_gfm.ASSETS).unlink(missing_ok=True)
        raise sentinel.ReadFailed(
            f"read_failed: GFM covers only {footprint.mean():.3f} of {pass_id}"
        )
    try:
        permanent = context.permanent_water(area)
    except context.MissingAux as e:  # read again, never "no water"
        raise sentinel.ReadFailed(str(e)) from e
    label = dry.label(permanent, flood)
    images = [sentinel.read_scene(s, area) for s in (reference, post)]
    out = []
    for row, col in p.windows:
        cut = (..., slice(row, row + SIZE), slice(col, col + SIZE))
        out.append(_stack(np.concatenate([quantize(i[cut]) for i in images]), label[cut]))
    DRY_PAIRS[pass_id] = reference.id
    return np.stack(out)


def read_all(
    tiles: list[str], read: Callable[[str], np.ndarray], workers: int = WORKERS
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


def read_split(
    wanted: list[str],
    read: Callable[[str], np.ndarray],
    session: Session,
    done: set[str],
    broken: dict[str, str],
    keep: Callable[[dict[str, np.ndarray]], None],
    workers: int = WORKERS,
) -> dict[str, str]:
    """Read the tiles that are neither `done` nor `broken`; each chunk of good ones goes to `keep`.

    Returns the tiles left over, with the reason: a network error that outlasted every wait, or no
    time. They are never counted as broken.
    """
    left = {t: "not read yet" for t in wanted if t not in done and t not in broken}
    for wait in (0, *WAITS):
        if not left or session.elapsed() + wait > LAST_READ:
            break
        if wait:
            print(f"{len(left)} tiles with network errors, again in {wait} s: {left}", flush=True)
            time.sleep(wait)
        todo = list(left)
        for i in range(0, len(todo), CHUNK):
            if session.elapsed() > LAST_READ:
                break
            got, bad = read_all(todo[i : i + CHUNK], read, workers)
            network = {t: why for t, why in bad.items() if why.startswith("ReadFailed")}
            keep(got)
            done.update(got)  # in place: the caller counts it
            broken |= {t: why for t, why in bad.items() if t not in network}
            left = {t: why for t, why in left.items() if t not in got and t not in broken}
            left |= network
            print(f"{len(done)} tiles read, {session.elapsed():.0f} s", flush=True)
    return left


def _count(pixels: np.ndarray, tiles: Iterable[np.ndarray]) -> None:
    """Add the label values of stored tiles to `pixels` (256 bins)."""
    for tile in tiles:
        pixels += np.bincount(tile[4].ravel(), minlength=256)


def _entry(wanted: int, tiles: int, pixels: np.ndarray, broken: dict[str, str]) -> dict:
    """One split's part of data_report.json."""
    labels = {k: int(pixels[v]) for k, v in CLASSES.items() if k != "seasonal"}
    total = max(sum(labels.values()), 1)
    return {
        "wanted": wanted,
        "tiles": tiles,
        "dropped": Counter(why.split(": ", 1)[1] for why in broken.values()),
        "broken": broken,
        "label_pixels": labels,
        "label_share": {k: round(v / total, 5) for k, v in labels.items()},
    }


def build_dry(work: Path, session: Session) -> tuple[dict[str, str], dict]:
    """Write dry_train.npz. Every session that gets here builds it anew: 8 passes, minutes."""
    passes = _dry_passes()
    broken: dict[str, str] = {}
    pixels, names = np.zeros(256, "int64"), []
    (work / "dry_train.npz").unlink(missing_ok=True)
    write_split("dry_train", {}, work)

    def keep(got: dict[str, np.ndarray]) -> None:
        tiles = {n: a for p in got for n, a in zip(passes[p].names, got[p], strict=True)}
        for name in [n for n, a in tiles.items() if (a[4] == IGNORE).all()]:
            broken[name] = "BadTile: no labelled pixel with both images"
            del tiles[name]
        write_split("dry_train", tiles, work)
        _count(pixels, tiles.values())
        names.extend(tiles)

    # one pass at a time: two of them may write the same cached read, and each holds a whole area
    left = read_split(list(passes), dry_pass, session, set(), broken, keep, workers=1)
    wanted = sum(len(p.windows) for p in passes.values())
    entry = _entry(wanted, len(names), pixels, broken)
    return left, entry | {"passes": len(passes), "references": DRY_PAIRS}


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
        f"# sweep on {n_tiles} `val` tiles, Planetary Computer pixels\n"
        f"# (pooled flood IoU {row['flood_iou']:.4f}); "
        "do not edit by hand.\n"
        f"[change_rule]\nvh_max = {row['vh_max']}\ndrop_min = {row['drop_min']}\n"
    )


def _csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, rows[0], lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def _keep(
    split: str, work: Path, pixels: np.ndarray, report: dict, tiles: dict[str, np.ndarray]
) -> None:
    write_split(split, tiles, work)
    _count(pixels, tiles.values())
    if split == "vn_dev":
        report["vn_dev_with_gfm"] += sum(bool((a[9] != IGNORE).any()) for a in tiles.values())


def main(
    work: Path | None = None,
    n_train: int | None = None,
    n_val: int | None = None,
    n_dev: int | None = None,
    previous: Path | None = None,
    extra: bool = False,
) -> dict:
    """Build `data`, or with `extra` only train_extra (n_train of it), as the job data_extra."""
    job = "data_extra" if extra else "data"
    work = work or work_dir(job)
    work.mkdir(parents=True, exist_ok=True)
    previous = previous or find(job)
    before = json.loads((previous / "progress.json").read_text("utf-8")) if previous else {}
    if before.get("finished", True):
        previous = None  # nothing to go on from
    number = before["session"] + 1 if previous else 1
    session = Session(work, job, elapsed0=session_age(), number=number)
    names = {"train": n_train, "val": n_val, "vn_dev": n_dev}
    if extra:
        names = {"train_extra": n_train}
    names = {split: split_tiles(split, n) for split, n in names.items()}
    if not extra:
        log_dev("build the vn_dev tiles in the data notebook, no score computed")
    only_labels = [t for split, tiles in names.items() if split != "vn_dev" for t in tiles]
    download(only_labels, layers=("label", "validity"))
    if not extra:
        download(names["vn_dev"])
    print(f"download finished after {session.elapsed():.0f} s", flush=True)
    _catalog()  # fill the cache once: the reading threads must not all write the file

    report: dict = {"commit": COMMIT, "geoid_revision": REVISION, "pixels": "planetary computer"}
    source = SPLITS_EXTRA if extra else SPLITS
    report |= {"splits_sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "splits": {}}
    old = json.loads((previous / "data_report.json").read_text("utf-8")) if previous else {}
    DEV_PAIRS.update(old.get("vn_dev_pairs", {}))
    report["vn_dev_with_gfm"] = old.get("vn_dev_with_gfm", 0)
    left: dict[str, str] = {}
    for split, wanted in names.items():
        path = work / f"{split}.npz"
        broken: dict[str, str] = {}
        pixels = np.zeros(256, "int64")
        if previous != work:  # equal only in a local rerun, whose tiles are already there
            path.unlink(missing_ok=True)
            if previous:
                shutil.copyfile(previous / path.name, path)
        write_split(split, {}, work)
        with zipfile.ZipFile(path) as z:
            done = {n.removesuffix(".npy") for n in z.namelist()}
        _check(done, split)
        if previous:
            broken = old["splits"][split]["broken"]
            for name, n in old["splits"][split]["label_pixels"].items():
                pixels[CLASSES[name]] = n
        read = dev_tile if split == "vn_dev" else pc_tile
        keep = partial(_keep, split, work, pixels, report)
        # out of time, it reads nothing and returns what is missing
        missing = read_split(wanted, read, session, done, broken, keep)
        left |= missing
        report["splits"][split] = _entry(len(wanted), len(done), pixels, broken)
        print(f"{split}: {len(done)}/{len(wanted)} tiles, {path.stat().st_size / 1e9:.2f} GB, "
              f"{session.elapsed():.0f} s, dropped "
              f"{dict(report['splits'][split]['dropped'])}", flush=True)  # fmt: skip
        if split == "val" and not missing:
            tiles = load_split("val", work)
            table = sweep(tiles)
            _csv(work / "sweep.csv", table)
            (work / "baseline.toml").write_text(baseline_toml(best(table), len(tiles)), "utf-8")
            del tiles
            print("change_rule:", best(table))
        if split == "vn_dev":
            report["vn_dev_pairs"] = DEV_PAIRS
    if not extra:
        missing, report["splits"]["dry_train"] = build_dry(work, session)
        left |= missing
        entry = report["splits"]["dry_train"]
        size = (work / "dry_train.npz").stat().st_size / 1e9
        print(f"dry_train: {entry['tiles']}/{entry['wanted']} tiles, {size:.2f} GB, "
              f"{session.elapsed():.0f} s, "
              f"dropped {dict(entry['dropped'])}", flush=True)  # fmt: skip
    report["hours"] = round(session.elapsed() / 3600, 3)
    text = json.dumps(report, indent=1)
    (work / "data_report.json").write_text(text, "utf-8")
    if left:
        print(f"UNFINISHED, the next session goes on: {left}", flush=True)
    # never dropped (Task 2.1), and resuming the same code would only fail again: an "error" makes
    # scripts/kaggle_run.py stop, and go on from these tiles with the next commit
    failed = before.get("left", {})
    stuck = [
        t
        for t, why in left.items()
        if why.startswith("ReadFailed") and failed.get(t, "").startswith("ReadFailed")
    ]
    error = {"error": f"unreadable in two sessions: {stuck}"} if stuck else {}
    session.write(finished=not left, left=left, **error)
    return json.loads(text)


if __name__ == "__main__":
    main(extra=os.environ.get("FLOODLENS_PART") == "extra")  # set by scripts/kaggle_run.py
