"""Extra model inputs as uint8 layers on an area's 10 m grid; 0 is always missing.

Training (kaggle/src/data_aux.py) and live runs store and read the same codes. A layer that cannot
be made raises context.MissingAux, never zeros.
"""

from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from functools import cache

import numpy as np

from floodlens import context, sentinel
from floodlens.preprocess import DB_RANGE, quantize, to_db
from floodlens.types import Area, Scene

# "before" = first day of the month of the "after" pass; passes of the same orbit, this much earlier
MIN_GAP, DAYS = 12, 365
N_PASSES, MIN_PASSES = 8, 4  # read per area and month; the fewest that make a statistic
SD_RANGE = (0.5, 10.0)  # dB; the lower end is the floor of the z-score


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


def load_aux(names: Iterable[str], area: Area, scene: Scene) -> dict[str, np.ndarray]:
    """{layer: (bands, H, W) uint8} for the "after" pass `scene`."""
    layers = {}
    for name in names:
        if name != "stats":
            raise ValueError(f"unknown layer: {name}")
        stats = reference_stats(area, scene.relative_orbit, month_start(scene))
        if stats is None:
            raise context.MissingAux(
                f"aux_missing: fewer than {MIN_PASSES} passes of orbit {scene.relative_orbit} "
                f"over {area.id} in the year before {month_start(scene)}"
            )
        layers[name] = np.concatenate([encode(stats[:2], *DB_RANGE), encode(stats[2:], *SD_RANGE)])
    return layers
