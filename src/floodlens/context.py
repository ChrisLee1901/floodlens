"""Auxiliary layers on an area's 10 m grid, from Planetary Computer (anonymous access).

Missing data raises MissingAux: it must never read as "no permanent water" or "flat".
"""

import hashlib
import json
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, date, datetime
from itertools import batched
from pathlib import Path

import numpy as np
from rasterio.warp import Resampling

from floodlens import sentinel
from floodlens.types import Area

PERMANENT_OCCURRENCE = 50  # percent, JRC Global Surface Water
CROPLAND = 40  # ESA WorldCover class
SEASONAL_SHARE = 0.3
MAX_UNSEEN = 0.01  # share of the grid that no off-season pass ever saw


class MissingAux(Exception):
    """An auxiliary layer is absent or does not cover the whole grid."""


@dataclass(frozen=True)
class Context:
    permanent: np.ndarray  # bool
    cropland: np.ndarray  # bool
    slope: np.ndarray  # float32, degrees
    seasonal: np.ndarray  # bool, often water-dark between 20/12 and 31/8


def _sign(collection: str, hrefs: list[str]) -> list[str]:
    url = f"https://planetarycomputer.microsoft.com/api/sas/v1/token/{collection}"

    def fetch():
        with urllib.request.urlopen(url, timeout=30) as r:
            return json.load(r)["token"]

    token = sentinel._retry(fetch)
    return [f"{h}?{token}" for h in hrefs]


def _layer(
    area: Area,
    collection: str,
    asset: str,
    resampling: Resampling,
    src_nodata: float | None = None,
    keep: Callable[[str], bool] = lambda item_id: True,
) -> np.ndarray:
    items = sentinel._search(collection=collection, bbox=area.bbox)
    hrefs = [f["assets"][asset]["href"] for f in items if keep(f["id"])]
    if not hrefs:
        raise MissingAux(f"aux_missing: no {collection} item over {area.id}")
    transform, shape = sentinel.grid(area)
    out = np.full(shape, np.nan, dtype="float32")
    for href in _sign(collection, hrefs):
        part = sentinel._read(href, area.epsg, transform, shape, resampling, src_nodata)
        np.copyto(out, part, where=np.isnan(out))
    if missing := int(np.isnan(out).sum()):
        raise MissingAux(f"aux_missing: {collection} leaves {missing} pixels of {area.id} empty")
    return out


def _slope(dem: np.ndarray) -> np.ndarray:
    dy, dx = np.gradient(dem, 10)
    return np.degrees(np.arctan(np.hypot(dx, dy))).astype("float32")


def _cache_path(area: Area, name: str) -> Path:
    key = hashlib.sha256(json.dumps([area.bbox, area.epsg]).encode()).hexdigest()[:12]
    return sentinel.CACHE / f"context-{area.id}-{name}-{key}.npz"


def _cached(path: Path, build: Callable[[], dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    if path.exists():
        with np.load(path) as f:
            return dict(f)
    layers = build()
    sentinel._write_cache(path, lambda f: np.savez_compressed(f, **layers))  # pyright: ignore[reportArgumentType]
    return layers


def _static(area: Area) -> dict[str, np.ndarray]:
    occurrence = _layer(area, "jrc-gsw", "occurrence", Resampling.nearest, src_nodata=255)
    worldcover = _layer(
        area,
        "esa-worldcover",
        "map",
        Resampling.nearest,
        src_nodata=0,
        keep=lambda item_id: "2021" in item_id,
    )
    dem = _layer(area, "cop-dem-glo-30", "data", Resampling.bilinear)
    return {
        "permanent": occurrence > PERMANENT_OCCURRENCE,
        "cropland": worldcover == CROPLAND,
        "slope": _slope(dem),
    }


def seasonal_mask(area: Area, year: int) -> np.ndarray:
    """Pixels with VH < -19 dB in 30% or more of the passes, 20/12-31/8, of the two years before."""
    scenes = []
    for y in (year - 2, year - 1):
        found = sentinel.find_scenes(area, date(y - 1, 12, 20), date(y, 8, 31))
        if not found:
            raise MissingAux(f"aux_missing: no pass over {area.id} for the {y} off-season")
        scenes += found
    transform, shape = sentinel.grid(area)

    def read_vh(scene):
        parts = [
            sentinel._read(h["vh"], area.epsg, transform, shape)
            for h in sentinel._hrefs(scene.items)
        ]
        return sentinel._mosaic(parts)

    seen = np.zeros(shape, dtype="uint16")
    dark = np.zeros(shape, dtype="uint16")
    # shortcut: a failed run restarts from zero, cache per pass if reads prove flaky
    with ThreadPoolExecutor(max_workers=4) as pool:
        for batch in batched(scenes, 4):  # bounds the number of full arrays in memory
            for vh in pool.map(read_vh, batch):
                seen += np.isfinite(vh)
                dark += vh < sentinel.DARK_VH
    if (unseen := float((seen == 0).mean())) > MAX_UNSEEN:
        raise MissingAux(f"aux_missing: {unseen:.1%} of {area.id} never seen off-season")
    return (seen > 0) & (dark >= SEASONAL_SHARE * seen)


def load(area: Area, year: int | None = None) -> Context:
    """Layers for passes of `year` (default: this year). Cached under runs/cache/."""
    year = year or datetime.now(UTC).year
    static = _cached(_cache_path(area, "static"), lambda: _static(area))
    seasonal = _cached(
        _cache_path(area, f"seasonal{year}"), lambda: {"seasonal": seasonal_mask(area, year)}
    )
    return Context(**static, **seasonal)
