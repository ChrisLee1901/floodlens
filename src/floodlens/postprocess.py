"""Turn (3, H, W) class probabilities into the class map (floodlens.types.CLASSES)."""

import tomllib
from datetime import date
from pathlib import Path

import numpy as np
from rasterio.features import sieve

from floodlens.context import SEASON_MONTHS, Context
from floodlens.infer import is_flood
from floodlens.types import CLASSES


def load_config(path: Path = Path("configs/postprocess.toml")) -> dict:
    return tomllib.loads(path.read_text("utf-8"))


def _spread(seed: np.ndarray, low: np.ndarray) -> np.ndarray:
    """The pixels of `low` joined to a seed through `low`, diagonals included."""
    out, found = seed & low, -1
    # row by row in the four directions, until a round finds nothing new
    # shortcut: up to 17 s on a noisy 40 km grid, label the clusters if hysteresis goes live
    while found != (found := int(out.sum())):
        for reached, allowed in ((out, low), (out.T, low.T)):
            for step in (1, -1):
                a, b = reached[::step], allowed[::step]
                for i in range(1, len(a)):
                    near = a[i - 1].copy()
                    near[1:] |= a[i - 1, :-1]
                    near[:-1] |= a[i - 1, 1:]
                    a[i] |= near & b[i]
    return out


def postprocess(
    prob: np.ndarray,
    ctx: Context,
    day: date,
    valid: np.ndarray,
    cfg: dict | None = None,
    seasonal_rule: bool = True,
) -> np.ndarray:
    """`day` is the pass date, `valid` the pixels with imagery; the rest stays 255.

    No `flood_threshold` in `cfg` means argmax. `hysteresis` = d lets flood spread from the pixels
    over the threshold to joined ones over threshold - d; argmax has none.
    Order: threshold, slope, 0.5 ha sieve on all water, then the seasonal relabel (so a patch is
    sized before it is split into seasonal and flood), then permanent water and nodata.
    `seasonal_rule=False` gives the map that `dry_fp_raw` is measured on: after slope and sieve.
    """
    cfg = cfg or load_config()
    valid = valid & np.isfinite(prob).all(axis=0)
    flat = ctx.slope <= cfg["max_slope_deg"]
    threshold, d = cfg.get("flood_threshold"), cfg.get("hysteresis")
    flood = valid & flat & is_flood(prob, threshold)
    if d and threshold is not None:
        flood = _spread(flood, valid & flat & (prob[2] >= threshold - d))
    permanent = valid & flat & ~flood & (prob[1] > prob[0])

    # cluster size counts all water, so a flood fringe along a river survives
    water = (flood | permanent | (ctx.permanent & valid)).astype("uint8")
    min_pixels = round(cfg["min_area_ha"] * 100)  # one 10 m pixel is 0.01 ha
    flood &= sieve(water, size=min_pixels, connectivity=8) == 1

    out = np.full(valid.shape, CLASSES["background"], dtype="uint8")
    out[permanent] = CLASSES["permanent"]
    out[flood] = CLASSES["flood"]
    month_day = f"{day:%m-%d}"
    # the window wraps over New Year
    if seasonal_rule and (month_day >= cfg["seasonal_from"] or month_day <= cfg["seasonal_to"]):
        often_dark = ctx.seasonal[SEASON_MONTHS.index(day.month)]
        out[flood & ctx.cropland & often_dark] = CLASSES["seasonal"]
    out[ctx.permanent] = CLASSES["permanent"]
    out[~valid] = CLASSES["nodata"]
    return out
