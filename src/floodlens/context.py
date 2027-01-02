"""Auxiliary layers on an area's 10 m grid.

`build` computes them from Planetary Computer (anonymous; minutes per area: scripts/build_aux.py).
`load`, used at runtime, only fetches the published file named in configs/prebuilt.toml.
Missing data raises MissingAux: it must never read as "no permanent water" or "flat".
"""

import hashlib
import json
import os
import tomllib
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
from rasterio.warp import Resampling

from floodlens import sentinel
from floodlens.types import Area, Scene

PERMANENT_OCCURRENCE = 50  # percent, JRC Global Surface Water
CROPLAND = 40  # ESA WorldCover class
SEASONAL_SHARE = 0.3
SEASON_MONTHS = (12, 1, 2, 3, 4, 5, 6, 7, 8)  # order of Context.seasonal
MONTH_MARGIN = timedelta(days=5)
DECEMBER_FROM = 15  # its mask only serves 20-31 Dec: an earlier start would take in late floods
MAX_UNSEEN = 0.01  # share of the grid that no pass of a month ever saw
# a published file built under other rules is refused; bump the number when the code changes meaning
RULE = f"v1 occ>{PERMANENT_OCCURRENCE} crop={CROPLAND} dark<{sentinel.DARK_VH:.6f}@{SEASONAL_SHARE}"
RULE += f" month+-{MONTH_MARGIN.days}d dec>={DECEMBER_FROM}"
AUX = Path("runs/prebuilt")
CONFIG = Path("configs/prebuilt.toml")


class MissingAux(Exception):
    """An auxiliary layer is absent, incomplete, altered or built under other rules."""


@dataclass(frozen=True)
class Context:
    permanent: np.ndarray  # bool
    cropland: np.ndarray  # bool
    slope: np.ndarray  # uint8, degrees rounded up (so "> 5" stays exact)
    seasonal: np.ndarray  # bool (9, H, W): often water-dark in each of SEASON_MONTHS


def _sign(collection: str, hrefs: list[str]) -> list[str]:
    url = f"https://planetarycomputer.microsoft.com/api/sas/v1/token/{collection}"

    def fetch():
        with urllib.request.urlopen(url, timeout=30) as r:
            return json.load(r)["token"]

    token = sentinel._retry(fetch)
    return [f"{h}?{token}" for h in hrefs]


def _sparse_layer(
    area: Area,
    collection: str,
    asset: str,
    resampling: Resampling,
    src_nodata: float | None = None,
    keep: Callable[[str], bool] = lambda item_id: True,
) -> np.ndarray:
    """One layer on the area's grid, NaN where no item has data; raises only when there is none."""
    items = sentinel._search(collection=collection, bbox=area.bbox)
    hrefs = [f["assets"][asset]["href"] for f in items if keep(f["id"])]
    if not hrefs:
        raise MissingAux(f"aux_missing: no {collection} item over {area.id}")
    transform, shape = sentinel.grid(area)
    out = np.full(shape, np.nan, dtype="float32")
    for href in _sign(collection, hrefs):
        part = sentinel._read(href, area.epsg, transform, shape, resampling, src_nodata)
        np.copyto(out, part, where=np.isnan(out))
    return out


def _layer(
    area: Area,
    collection: str,
    asset: str,
    resampling: Resampling,
    src_nodata: float | None = None,
    keep: Callable[[str], bool] = lambda item_id: True,
) -> np.ndarray:
    """The same, but a single empty pixel raises: a live run never guesses."""
    out = _sparse_layer(area, collection, asset, resampling, src_nodata, keep)
    if missing := int(np.isnan(out).sum()):
        raise MissingAux(f"aux_missing: {collection} leaves {missing} pixels of {area.id} empty")
    return out


def _degrees(dem: np.ndarray) -> np.ndarray:
    dy: np.ndarray  # annotated: the inferred np.gradient types take pyright minutes
    dx: np.ndarray
    dy, dx = np.gradient(dem, 10)
    return np.degrees(np.arctan(np.hypot(dx, dy)))


def _slope(dem: np.ndarray) -> np.ndarray:
    return np.ceil(_degrees(dem)).astype("uint8")


def permanent_water(area: Area) -> np.ndarray:
    """JRC permanent water; raises MissingAux rather than say "no water"."""
    occurrence = _layer(area, "jrc-gsw", "occurrence", Resampling.nearest, src_nodata=255)
    return occurrence > PERMANENT_OCCURRENCE


def _static(area: Area) -> dict[str, np.ndarray]:
    key = hashlib.sha256(json.dumps([area.bbox, area.epsg, RULE]).encode()).hexdigest()[:12]
    path = sentinel.CACHE / f"context-{area.id}-static-{key}.npz"
    if path.exists():
        with np.load(path) as f:
            return dict(f)
    permanent = permanent_water(area)
    worldcover = _layer(
        area,
        "esa-worldcover",
        "map",
        Resampling.nearest,
        src_nodata=0,
        keep=lambda item_id: "2021" in item_id,
    )
    layers = {
        "permanent": permanent,
        "cropland": worldcover == CROPLAND,
        "slope": _slope(_layer(area, "cop-dem-glo-30", "data", Resampling.bilinear)),
    }
    sentinel._write_cache(path, lambda f: np.savez_compressed(f, **layers))  # pyright: ignore[reportArgumentType]
    return layers


def month_window(season: int, month: int) -> tuple[date, date]:
    """The month of a season (December belongs to the next year's) widened by MONTH_MARGIN;
    December starts on DECEMBER_FROM instead."""
    year = season - 1 if month == 12 else season
    first = date(year, month, 1)
    following = date(year + (month == 12), month % 12 + 1, 1)
    start = first.replace(day=DECEMBER_FROM) if month == 12 else first - MONTH_MARGIN
    return start, following - timedelta(days=1) + MONTH_MARGIN


def _day(scene: Scene) -> date:
    return scene.acquired.date()


def _bits(scene: Scene, area: Area) -> np.ndarray:
    """(2, H, W) bool: seen and dark pixels of one pass, cached packed so a build resumes."""
    path = sentinel._cache_path(scene, area, "bits.npz", sentinel.DARK_VH)
    transform, shape = sentinel.grid(area)
    if path.exists():
        with np.load(path) as f:
            return np.unpackbits(f["bits"], count=2 * shape[0] * shape[1]).reshape(2, *shape) > 0
    vh = sentinel._mosaic(
        [sentinel._read(h["vh"], area.epsg, transform, shape) for h in sentinel._hrefs(scene.items)]
    )
    bits = np.stack([np.isfinite(vh), vh < sentinel.DARK_VH])
    sentinel._write_cache(path, lambda f: np.savez_compressed(f, bits=np.packbits(bits)))
    return bits


def _count(area: Area, scenes: list[Scene], windows: list[list[tuple[date, date]]]) -> np.ndarray:
    """(2, len(windows), H, W): in how many passes of each month a pixel was seen and dark."""
    counts: np.ndarray = np.zeros((2, len(windows), *sentinel.grid(area)[1]), dtype="uint8")
    with ThreadPoolExecutor(max_workers=4) as pool:
        for at in range(0, len(scenes), 4):  # bounds the number of full arrays in memory
            batch = scenes[at : at + 4]
            for scene, bits in zip(batch, pool.map(lambda x: _bits(x, area), batch), strict=True):
                for i, both in enumerate(windows):
                    if any(start <= _day(scene) <= end for start, end in both):
                        counts[:, i] += bits
    return counts


def seasonal_masks(area: Area, year: int) -> np.ndarray:
    """(9, H, W): for each of SEASON_MONTHS, VH < -19 dB in 30% or more of the passes in its
    month_window, over the two seasons before `year`."""
    seasons = (year - 2, year - 1)
    found: list[Scene] = []
    for season in seasons:
        start = month_window(season, SEASON_MONTHS[0])[0]
        found += sentinel.find_scenes(area, start, month_window(season, SEASON_MONTHS[-1])[1])
    scenes = list({x.id: x for x in found}.values())
    windows = [[month_window(s, m) for s in seasons] for m in SEASON_MONTHS]
    for month, both in zip(SEASON_MONTHS, windows, strict=True):
        for season, (start, end) in zip(seasons, both, strict=True):
            if not any(start <= _day(x) <= end for x in scenes):
                raise MissingAux(f"aux_missing: no pass over {area.id} around {season}-{month:02d}")

    counts = _count(area, scenes, windows)
    seen, dark = counts[0], counts[1]
    for i, month in enumerate(SEASON_MONTHS):
        if (unseen := float((seen[i] == 0).mean())) > MAX_UNSEEN:
            raise MissingAux(f"aux_missing: {unseen:.1%} of {area.id} never seen, month {month}")
    return (seen > 0) & (dark >= SEASONAL_SHARE * seen)


def build(area: Area, year: int) -> Context:
    """Layers for passes of `year`, computed from the sources. Slow: not for runtime."""
    return Context(**_static(area), seasonal=seasonal_masks(area, year))


def save(area: Area, year: int, ctx: Context) -> Path:
    return write(area, str(year), RULE, asdict(ctx))


def write(area: Area, key: str, rule: str, arrays: dict[str, np.ndarray]) -> Path:
    """The file to publish as `key` of an area; `published` reads it back."""
    path = AUX / f"aux-{area.id}-{key}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        layers = dict(arrays, rule=rule, bbox=area.bbox, epsg=area.epsg)
        np.savez_compressed(f, **layers)  # pyright: ignore[reportArgumentType]
    return path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(area: Area, year: int | None = None, config: Path | None = None) -> Context:
    """Layers for passes of `year` (default: this year): local copy or the GitHub Release."""
    layers = published(area, str(year or datetime.now(UTC).year), RULE, config)
    return Context(**{k: layers[k] for k in ("permanent", "cropland", "slope", "seasonal")})


def published(area: Area, key: str, rule: str, config: Path | None = None) -> dict[str, np.ndarray]:
    """The arrays of a prebuilt file, its SHA-256, rule and grid checked."""
    config = config or CONFIG
    entry = tomllib.loads(config.read_text("utf-8")).get(area.id, {}).get(key)
    if not entry:
        raise MissingAux(f"aux_missing: no entry for {area.id} {key} in {config}")
    path = AUX / f"aux-{area.id}-{key}.npz"
    if not path.exists() or _sha256(path) != entry["sha256"]:
        _download(entry["url"], entry["sha256"], path)
    with np.load(path) as f:
        if str(f["rule"]) != rule:
            raise MissingAux(f"aux_missing: {path} was built with other rules: {f['rule']}")
        if tuple(f["bbox"]) != area.bbox or int(f["epsg"]) != area.epsg:
            raise MissingAux(f"aux_missing: {path} was built for another grid of {area.id}")
        return dict(f)


def _download(url: str, sha256: str, path: Path) -> None:
    def fetch():
        with urllib.request.urlopen(url, timeout=120) as r:
            return r.read()

    try:
        data = sentinel._retry(fetch)
    except sentinel.ReadFailed as e:
        raise MissingAux(f"aux_missing: download of {url} failed: {e}") from e
    if hashlib.sha256(data).hexdigest() != sha256:
        raise MissingAux(f"aux_missing: wrong SHA-256 for {url}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_bytes(data)
    tmp.replace(path)
