"""Extra model inputs as uint8 layers on an area's 10 m grid; 0 is always missing.

Training (kaggle/src/data_aux.py) and live runs store and read the same codes. A layer that cannot
be made raises context.MissingAux, never zeros.
"""

import re
import urllib.request
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from functools import cache
from pathlib import Path

import numpy as np
from rasterio.features import geometry_mask
from rasterio.transform import from_bounds
from rasterio.warp import Resampling

from floodlens import context, sentinel
from floodlens.preprocess import (
    DB_RANGE,
    HAND_RANGE,
    OPTICAL_RANGES,
    SD_RANGE,
    SLOPE_RANGE,
    quantize,
    to_db,
)
from floodlens.types import Area, Scene

# "before" = first day of the month of the "after" pass; passes of the same orbit, this much earlier
MIN_GAP, DAYS = 12, 365
N_PASSES, MIN_PASSES = 8, 4  # read per area and month; the fewest that make a statistic
# of a published file, like context.RULE: bump the number when the code changes meaning
STATS_RULE = f"v1 {MIN_GAP}-{DAYS}d passes {MIN_PASSES}-{N_PASSES} db={DB_RANGE} sd={SD_RANGE}"
# GLO-30 HAND (ASF): the same one-degree cells and names as the DEM items, public
HAND_URL = "https://glo-30-hand.s3.amazonaws.com/v1/2021/{}.tif"
# Sentinel-2 composite (I4)
S2 = "sentinel-2-l2a"
S2_SCENES = 4  # per MGRS tile, the least cloudy
S2_BANDS = ("B03", "B08", "B11")  # the order of OPTICAL_RANGES
S2_BAND_IDS = (2, 7, 11)  # their band_id in the product metadata
# some older items of baseline >= 04.00 hold values without its +1000: ask their metadata
BOA_DOUBT = "2022-01-25"  # acquisitions before the day the baseline came into use
SCL_BAD = (0, 1, 3, 8, 9, 10, 11)  # no data, defective, cloud shadow, cloud, cirrus, snow


def encode(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """uint8 codes 1..255 evenly over lo..hi, clipped; NaN -> 0."""
    codes = np.rint((np.clip(x, lo, hi) - lo) * 254 / (hi - lo)) + 1
    return np.nan_to_num(codes, nan=0).astype("uint8")


def month_start(scene: Scene) -> date:
    return scene.acquired.date().replace(day=1)


@cache
def reference_passes(area: Area, orbit: int, before: date, days: int) -> tuple[Scene, ...]:
    """At most N_PASSES passes of this orbit, `before - days` to `before - 12`, spread evenly,
    oldest first."""
    start, end = before - timedelta(days=days), before - timedelta(days=MIN_GAP)
    # checked again here: a catalogue date range includes both ends and a pass can run over midnight
    found = [
        s
        for s in sentinel.find_scenes(area, start, end)
        if s.relative_orbit == orbit and start <= s.acquired.date() <= end
    ]
    found.sort(key=lambda s: s.acquired)
    spread = np.unique(np.rint(np.linspace(0, len(found) - 1, min(N_PASSES, len(found)))))
    return tuple(found[int(i)] for i in spread)


def reference_stats(
    area: Area,
    orbit: int,
    before: date,
    days: int = DAYS,
    min_passes: int = MIN_PASSES,
) -> np.ndarray | None:
    """(4, H, W) dB: median VV, VH and standard deviation VV, VH; NaN where fewer than
    `min_passes` passes have the pixel. None when the catalogue has fewer passes."""
    passes = reference_passes(area, orbit, before, days)
    if len(passes) < min_passes:
        return None
    items = tuple(i for s in passes for i in s.items)
    hrefs = dict(zip(items, sentinel._hrefs(items), strict=True))  # one search for all passes
    with ThreadPoolExecutor(max_workers=4) as pool:
        images = list(
            pool.map(lambda s: sentinel.read_scene(s, area, [hrefs[i] for i in s.items]), passes)
        )
    out = []
    for band in range(2):  # one at a time: a 40 km area holds 0.5 GB per band
        stack = np.stack([to_db(image[band]) for image in images])
        few = np.isfinite(stack).sum(axis=0) < min_passes
        stack[:, few] = 0  # nanmedian warns about an empty pixel; it is set to NaN below
        median, sd = np.nanmedian(stack, axis=0), np.nanstd(stack, axis=0)
        median[few], sd[few] = np.nan, np.nan
        out.append((median, sd))
    return np.stack([out[0][0], out[1][0], out[0][1], out[1][1]]).astype("float32")


def stats_codes(area: Area, orbit: int, before: date) -> np.ndarray:
    """(4, H, W) uint8 codes of `reference_stats`; MissingAux when there are too few passes."""
    stats = reference_stats(area, orbit, before)
    if stats is None:
        raise context.MissingAux(
            f"aux_missing: fewer than {MIN_PASSES} passes of orbit {orbit} "
            f"over {area.id} in the year before {before}"
        )
    return np.concatenate([encode(stats[:2], *DB_RANGE), encode(stats[2:], *SD_RANGE)])


def stats_key(orbit: int, before: date) -> str:
    return f"stats-{orbit}-{before:%Y-%m}"


def save_stats(area: Area, orbit: int, before: date) -> Path:
    codes = stats_codes(area, orbit, before)
    return context.write(area, stats_key(orbit, before), STATS_RULE, {"stats": codes})


def load_stats(area: Area, orbit: int, before: date) -> np.ndarray:
    """The published `stats_codes`: a live run never computes them (8 passes per area)."""
    return context.published(area, stats_key(orbit, before), STATS_RULE)["stats"]


def single_passes(area: Area, scene: Scene, skip: date | None) -> np.ndarray:
    """(4, H, W) `quantize` codes: near VV, VH (the latest pass 12-60 days before `scene`) and far
    VV, VH (61-365 days), among the passes of the statistics; the day `skip` is left out. Zeros
    where there is none."""
    passes = reference_passes(area, scene.relative_orbit, month_start(scene), DAYS)
    out = []
    for lo, hi in ((MIN_GAP, 60), (61, DAYS)):
        fit = [
            s
            for s in passes
            if lo <= (scene.acquired.date() - s.acquired.date()).days <= hi
            and s.acquired.date() != skip
        ]
        if fit:
            out.append(quantize(sentinel.read_scene(fit[-1], area)))  # oldest first: the latest
        else:
            out.append(np.zeros((2, *sentinel.grid(area)[1]), "uint8"))
    return np.concatenate(out)


def _static(area: Area) -> np.ndarray:
    """(3, H, W) uint8: WorldCover 2021 code, slope and HAND codes; 0 where there is none.
    MissingAux only without any item: open sea has no land cover, in training as live."""
    cover = context._sparse_layer(
        area,
        "esa-worldcover",
        "map",
        Resampling.nearest,
        src_nodata=0,
        keep=lambda item_id: "2021" in item_id,
    )
    cells: list[str] = []  # the DEM's item ids name the HAND files
    dem = context._sparse_layer(
        area,
        "cop-dem-glo-30",
        "data",
        Resampling.bilinear,
        keep=lambda item_id: not cells.append(item_id),
    )
    slope = context._degrees(dem)
    slope[np.isnan(dem)] = np.nan  # the gradient does not look at the pixel itself
    transform, shape = sentinel.grid(area)
    hand = np.full(shape, np.nan, dtype="float32")
    for cell in cells:
        url = HAND_URL.format(cell.replace("_DEM", "_HAND"))
        part = sentinel._read(url, area.epsg, transform, shape, Resampling.bilinear)
        np.copyto(hand, part, where=np.isnan(hand))
    return np.stack(
        [
            np.nan_to_num(cover, nan=0).astype("uint8"),
            encode(slope, *SLOPE_RANGE),
            encode(hand, *HAND_RANGE),
        ]
    )


def _baseline(item: dict) -> str:
    return item["properties"]["s2:processing_baseline"]


def _covered(item: dict, area: Area) -> float:
    """Share of the area's box inside the item's footprint, to two decimals."""
    inside = geometry_mask(
        [item["geometry"]], (100, 100), from_bounds(*area.bbox, 100, 100), invert=True
    )
    return round(float(inside.mean()), 2)


@cache
def optical_scenes(area: Area, before: date) -> tuple[dict, ...]:
    """Catalogue items of the composite: `before - 365` to `before - 12`, S2_SCENES of each MGRS
    tile: the ones covering most of the area first, then the least cloudy."""
    start, end = before - timedelta(days=DAYS), before - timedelta(days=MIN_GAP)
    # limit: a year over one area fits in one page, so one request
    found = sentinel._search(collection=S2, bbox=area.bbox, datetime=f"{start}/{end}", limit=1000)
    once = {}  # an acquisition processed twice counts once, the newest processing
    for item in sorted(found, key=_baseline):
        p = item["properties"]
        day = datetime.fromisoformat(p["datetime"]).date()
        if start <= day <= end and all(b in item["assets"] for b in (*S2_BANDS, "SCL")):
            once[p["s2:mgrs_tile"], p["datetime"]] = item
    tiles: dict[str, list[dict]] = {}
    # a cloudless sliver at an orbit edge must not take the place of a scene of the whole area
    for (tile, _), item in sorted(
        once.items(),
        key=lambda kv: (-_covered(kv[1], area), kv[1]["properties"]["eo:cloud_cover"], kv[0]),
    ):
        tiles.setdefault(tile, []).append(item)
    return tuple(item for tile in sorted(tiles) for item in tiles[tile][:S2_SCENES])


def _boa_offsets(href: str) -> list[int]:
    """BOA_ADD_OFFSET of S2_BANDS as the product metadata has them; 0 where it has none."""

    def fetch() -> str:
        with urllib.request.urlopen(href, timeout=30) as r:
            return r.read().decode()

    text = sentinel._retry(fetch)  # unreadable is ReadFailed, never "no offset"
    found = dict(re.findall(r'<BOA_ADD_OFFSET band_id="(\d+)">(-?\d+)<', text))
    return [int(found.get(str(i), 0)) for i in S2_BAND_IDS]


def _optical(area: Area, before: date) -> np.ndarray:
    """(3, H, W) uint8 codes of B03, B08, B11: per pixel the median reflectance of the clear looks
    before the month `before`; 0 where never clear. Training, vn_dev and live all use this."""
    items = optical_scenes(area, before)
    if not items:
        raise context.MissingAux(
            f"aux_missing: no {S2} item over {area.id} in the year before {before}"
        )
    names = (*S2_BANDS, "SCL")
    new = [_baseline(i) >= "04.00" for i in items]
    doubt = [n and i["properties"]["datetime"] < BOA_DOUBT for n, i in zip(new, items, strict=True)]
    wanted = [i["assets"][n]["href"] for i in items for n in names]
    wanted += [
        i["assets"]["product-metadata"]["href"] for i, d in zip(items, doubt, strict=True) if d
    ]
    # one token for all the files of the area
    hrefs = iter(context._sign(S2, wanted))
    signed = [{n: next(hrefs) for n in names} for _ in items]
    # what is added to each band's values: -1000 since baseline 04.00
    offsets = [
        _boa_offsets(next(hrefs)) if d else [-1000 * n] * 3 for n, d in zip(new, doubt, strict=True)
    ]
    transform, shape = sentinel.grid(area)

    def read(href: str, resampling: Resampling = Resampling.bilinear) -> np.ndarray:
        return sentinel._read(href, area.epsg, transform, shape, resampling, 0)

    def clear(files: dict[str, str]) -> np.ndarray:
        scl = read(files["SCL"], Resampling.nearest)
        return ~(np.isnan(scl) | np.isin(scl, SCL_BAD))

    out = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        masks = list(pool.map(clear, signed))
        for b, (band, (lo, hi)) in enumerate(zip(S2_BANDS, OPTICAL_RANGES.values(), strict=True)):

            def one(i: int, b: int = b, band: str = band) -> np.ndarray:
                values = (read(signed[i][band]) + offsets[i][b]) / 10000
                values[~masks[i]] = np.nan
                return values

            stack = np.stack(list(pool.map(one, range(len(items)))))  # one band at a time
            never = np.isnan(stack).all(axis=0)
            stack[:, never] = 0  # nanmedian warns about an empty pixel
            median = np.nanmedian(stack, axis=0, overwrite_input=True)
            median[never] = np.nan
            out.append(encode(median, lo, hi))
    return np.stack(out)


def load_aux(names: Iterable[str], area: Area, scene: Scene | None) -> dict[str, np.ndarray]:
    """{layer: (bands, H, W) uint8} for the "after" pass `scene`; `static` needs none."""
    layers = {}
    for name in names:
        if name == "static":
            layers[name] = _static(area)
            continue
        if name not in ("stats", "optical"):
            raise ValueError(f"unknown layer: {name}")
        if scene is None:
            raise ValueError(f"{name} needs the pass")
        if name == "optical":
            layers[name] = _optical(area, month_start(scene))
            continue
        layers[name] = stats_codes(area, scene.relative_orbit, month_start(scene))
    return layers
