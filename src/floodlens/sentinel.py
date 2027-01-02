"""Find and read Sentinel-1 RTC passes on Microsoft Planetary Computer (anonymous access)."""

import hashlib
import json
import math
import os
import re
import time
import tomllib
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import BinaryIO

import numpy as np
import rasterio
from pystac_client import Client
from rasterio.transform import Affine, from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import Resampling, transform_bounds

from floodlens.types import Area, Scene

STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"
SAS = "https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-1-rtc"
COLLECTION = "sentinel-1-rtc"
CACHE = Path("runs/cache")
BANDS = ("vv", "vh")
SLICE_GAP = timedelta(minutes=5)
DARK_VH = 10 ** (-19 / 10)  # -19 dB on the linear scale
GDAL = {
    "GDAL_HTTP_CONNECTTIMEOUT": 15,
    "GDAL_HTTP_TIMEOUT": 120,
    # GDAL remembers a failed open, so a transient 5xx must be retried inside GDAL itself
    "GDAL_HTTP_MAX_RETRY": 3,
    "GDAL_HTTP_RETRY_DELAY": 2,
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
}

_cached_token: tuple[str, datetime] | None = None


class ReadFailed(Exception):
    """Network or raster read still failing after the retries."""


def _retry[T](fn: Callable[[], T]) -> T:
    for delay, refused in ((2, 30), (4, 60), (8, 120), (0, 0)):
        try:
            return fn()
        except Exception as e:  # STAC, HTTP and GDAL each raise their own types
            if not delay:
                raise ReadFailed(f"read_failed: {e}") from e
            # "rate limited", HTTP 429: asking again within seconds only prolongs it
            limited = re.search(r"rate limit|too many requests|\b429\b", str(e), re.IGNORECASE)
            time.sleep(refused if limited else delay)
    raise AssertionError("unreachable")


def load_areas(path: Path = Path("configs/areas.toml")) -> dict[str, Area]:
    raw = tomllib.loads(path.read_text("utf-8"))
    return {k: Area(id=k, **{**v, "bbox": tuple(v["bbox"])}) for k, v in raw.items()}


def _search(collection: str = COLLECTION, **query) -> list[dict]:
    def run():
        client = Client.open(STAC, timeout=60)
        return client.search(collections=[collection], **query).item_collection_as_dict()

    return _retry(run)["features"]


def find_scenes(area: Area, start: date, end: date) -> list[Scene]:
    """Passes between two days (both included), oldest first."""
    features = _search(bbox=area.bbox, datetime=f"{start:%Y-%m-%d}/{end:%Y-%m-%d}")
    slices = sorted(
        (
            f["properties"][
                "platform"
            ].lower(),  # the catalog mixes "SENTINEL-1A" and "sentinel-1a"
            f["properties"]["sat:relative_orbit"],
            datetime.fromisoformat(f["properties"]["datetime"]),
            f["id"],
        )
        for f in features
        if all(b in f["assets"] for b in BANDS)
    )
    groups: list[list[tuple]] = []
    for s in slices:
        last = groups[-1][-1] if groups else None
        if last and s[:2] == last[:2] and s[2] - last[2] < SLICE_GAP:
            groups[-1].append(s)
        else:
            groups.append([s])
    scenes = [
        Scene(
            id=f"{area.id}_{t:%Y%m%dT%H%M}_{orbit}",
            area=area.id,
            acquired=t,
            platform=platform,
            relative_orbit=orbit,
            items=tuple(x[3] for x in g),
        )
        for g in groups
        for platform, orbit, t, _ in g[:1]
    ]
    return sorted(scenes, key=lambda s: s.acquired)


def pick_reference(scene: Scene, candidates: list[Scene], area: Area | None = None) -> Scene | None:
    """The "before" pass: same orbit, 12-60 days earlier, least water-dark VH (ADR 0003).

    Coverage and dark share are measured on the pixels the target pass has.
    """
    eligible = [
        c
        for c in candidates
        if c.area == scene.area
        and c.relative_orbit == scene.relative_orbit
        and 12 <= (scene.acquired.date() - c.acquired.date()).days <= 60
    ]
    if not eligible:
        return None
    area = area or load_areas()[scene.area]
    seen = np.isfinite(read_scene(scene, area)[1])
    if not seen.any():
        return None
    with ThreadPoolExecutor(max_workers=4) as pool:
        stats = list(pool.map(lambda c: _reference_stats(c, scene, area, seen), eligible))
    scored = [(s, c) for s, c in zip(stats, eligible, strict=True) if s["coverage"] > 0]
    if not scored:
        return None
    # a sliver of a pass can look perfectly dry: only compare passes covering about as much
    enough = 0.9 * max(s["coverage"] for s, _ in scored)
    return min((x for x in scored if x[0]["coverage"] >= enough), key=lambda x: x[0]["dark_share"])[
        1
    ]


def _reference_stats(candidate: Scene, target: Scene, area: Area, seen: np.ndarray) -> dict:
    """{coverage, dark_share} of a candidate on the target's valid pixels. Cached as JSON."""
    path = _cache_path(candidate, area, "json", target.items)
    if path.exists():
        return json.loads(path.read_text())
    transform, shape = grid(area)
    hrefs = _hrefs(candidate.items)
    vh = _mosaic([_read(h["vh"], area.epsg, transform, shape) for h in hrefs])[seen]
    valid = vh[np.isfinite(vh)]
    stats = {
        "coverage": valid.size / vh.size,
        "dark_share": float((valid < DARK_VH).mean()) if valid.size else None,
    }
    _write_cache(path, lambda f: f.write(json.dumps(stats).encode()))
    return stats


def grid(area: Area) -> tuple[Affine, tuple[int, int]]:
    """The area's 10 m UTM grid: transform and (height, width)."""
    left, bottom, right, top = transform_bounds("EPSG:4326", f"EPSG:{area.epsg}", *area.bbox)
    x0, y1 = math.floor(left / 10) * 10, math.ceil(top / 10) * 10
    shape = (math.ceil((y1 - bottom) / 10), math.ceil((right - x0) / 10))
    return from_origin(x0, y1, 10, 10), shape


def _fetch_token() -> tuple[str, datetime]:
    with urllib.request.urlopen(SAS, timeout=30) as r:
        body = json.load(r)
    return body["token"], datetime.fromisoformat(body["msft:expiry"])


def _token() -> str:
    global _cached_token
    if _cached_token is None or _cached_token[1] - datetime.now(UTC) < timedelta(minutes=5):
        _cached_token = _fetch_token()
    return _cached_token[0]


def _hrefs(ids: tuple[str, ...]) -> list[dict[str, str]]:
    found = {f["id"]: {b: f["assets"][b]["href"] for b in BANDS} for f in _search(ids=list(ids))}
    if missing := [i for i in ids if i not in found]:
        raise ReadFailed(f"read_failed: items not in the catalog: {missing}")
    return [found[i] for i in ids]


def _read_band(
    href: str,
    epsg: int,
    transform: Affine,
    shape: tuple[int, int],
    resampling: Resampling = Resampling.bilinear,
    src_nodata: float | None = None,
) -> np.ndarray:
    """One raster warped onto the grid; NaN where it has nothing."""
    # our token only goes to the Sentinel-1 blobs; other callers pass signed or public URLs
    if href.startswith("https://") and "sentinel1" in href and "?" not in href:
        href = f"{href}?{_token()}"
    with (
        rasterio.Env(**GDAL),
        rasterio.open(href) as src,
        WarpedVRT(
            src,
            crs=f"EPSG:{epsg}",
            transform=transform,
            height=shape[0],
            width=shape[1],
            resampling=resampling,
            src_nodata=src.nodata if src_nodata is None else src_nodata,
            dtype="float32",
            nodata=math.nan,
        ) as vrt,
    ):
        return vrt.read(1)


def _read(href: str, *grid_and_resampling) -> np.ndarray:
    return _retry(lambda: _read_band(href, *grid_and_resampling))


def _mosaic(slices: list[np.ndarray]) -> np.ndarray:
    """Fill each pixel from the first slice that has it."""
    out = np.full(slices[0].shape, np.nan, dtype="float32")
    for part in slices:
        part[~(part > 0)] = np.nan  # backscatter is positive; anything else is no data
        np.copyto(out, part, where=np.isnan(out))
    return out


def _cache_path(scene: Scene, area: Area, suffix: str, *extra: object) -> Path:
    key = json.dumps([scene.items, area.bbox, area.epsg, *extra])
    return CACHE / f"{scene.id}-{hashlib.sha256(key.encode()).hexdigest()[:12]}.{suffix}"


def _write_cache(path: Path, write: Callable[[BinaryIO], object]) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("wb") as f:
        write(f)
    tmp.replace(path)  # a killed run must not leave a truncated cache entry


def coverage(scene: Scene, area: Area) -> float:
    """Share of the area's grid the pass has data on."""
    everywhere = np.ones(grid(area)[1], dtype=bool)
    return _reference_stats(scene, scene, area, everywhere)["coverage"]


def read_scene(scene: Scene, area: Area, hrefs: list[dict[str, str]] | None = None) -> np.ndarray:
    """(2, H, W) linear VV, VH on the area's grid; NaN where there is no image. Cached.

    `hrefs`, one per item of the scene, saves a catalogue search.
    """
    path = _cache_path(scene, area, "npy")
    if path.exists():
        return np.load(path)

    transform, shape = grid(area)
    hrefs = hrefs or _hrefs(scene.items)
    jobs = [h[band] for band in BANDS for h in hrefs]
    with ThreadPoolExecutor(max_workers=4) as pool:
        parts = list(pool.map(lambda href: _read(href, area.epsg, transform, shape), jobs))
    n = len(hrefs)
    out = np.stack([_mosaic(parts[i * n : (i + 1) * n]) for i in range(len(BANDS))])
    _write_cache(path, lambda f: np.save(f, out))
    return out
