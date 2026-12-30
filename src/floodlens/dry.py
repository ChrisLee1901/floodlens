"""Choose the dry-season passes: rules in docs/superpowers/plans/phases/00-shared.md."""

import csv
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

import numpy as np
from rasterio.warp import transform_bounds

from floodlens import sentinel
from floodlens.types import CLASSES, Area, Scene

TRAIN = {"quang-nam": 3, "quang-ngai": 3, "le-thuy": 2}  # never hue: it overlaps vn_test
EVAL = {"hue": 2, "quang-nam": 2, "quang-ngai": 2, "le-thuy": 2}
TRAIN_YEAR, EVAL_YEAR = 2025, 2026
MONTHS = {2: (1, 6), 3: (1, 2, 6)}
MAX_FLOOD_SHARE = 0.005  # of the pixels GFM judged; above this the pass counts as flooded
MIN_GFM_FOOTPRINT = 0.5  # of the grid (GFM leaves out the sea): the pass must be on GFM's swath
# no floor on the judged share: GFM's exclusion mask alone removes about half of the footprint
MIN_COVERAGE = 0.9

Box = tuple[float, float, float, float]


def rejection(stats: dict) -> str | None:
    """Why a pass cannot be a dry pass, or None."""
    if stats["s1_coverage"] < MIN_COVERAGE:
        return "s1_coverage"
    if stats["gfm_footprint_share"] < MIN_GFM_FOOTPRINT:
        return "gfm_missing"
    if stats["gfm_flood_share"] > MAX_FLOOD_SHARE:
        return "gfm_flood"
    return None


def label(permanent: np.ndarray, gfm_flood: np.ndarray) -> np.ndarray:
    """dry_train label: JRC permanent water, background, and 255 (ignore) where GFM sees flood."""
    out = np.where(gfm_flood == 1, CLASSES["nodata"], CLASSES["background"]).astype("uint8")
    out[permanent] = CLASSES["permanent"]
    return out


def pick(
    scenes: list[Scene], year: int, n: int, check: Callable[[Scene], dict]
) -> list[tuple[Scene, dict]]:
    """One pass per month, nearest the 15th, skipping flooded or unverifiable ones.

    `check` returns the stats `rejection` reads.
    """
    chosen = []
    for month in MONTHS[n]:
        in_month = [s for s in scenes if (s.acquired.year, s.acquired.month) == (year, month)]
        for scene in sorted(in_month, key=lambda s: (abs(s.acquired.day - 15), s.acquired)):
            if not any(  # without a "before" pass the pair cannot be built
                c.relative_orbit == scene.relative_orbit
                and 12 <= (scene.acquired.date() - c.acquired.date()).days <= 60
                for c in scenes
            ):
                continue
            stats = check(scene)
            if not rejection(stats):
                chosen.append((scene, stats))
                break
        else:
            raise ValueError(f"no dry pass for {year}-{month:02d}")
    return chosen


def vn_test_bounds(path: Path = Path("data/splits.csv")) -> list[Box]:
    """Lon/lat boxes of the locked vn_test tiles (bounds only, never their data)."""
    with path.open(encoding="utf-8") as f:
        return [
            (float(r["minx"]), float(r["miny"]), float(r["maxx"]), float(r["maxy"]))
            for r in csv.DictReader(f)
            if r["split"] == "vn_test"
        ]


class DryPass(NamedTuple):
    scene: Scene
    area: Area
    windows: list[tuple[int, int]]
    gfm_footprint_share: float  # as recorded when the date was locked

    @property
    def names(self) -> list[str]:
        """One dry_train tile per window."""
        return [f"{self.scene.id}_{row}_{col}" for row, col in self.windows]


def train_passes(
    passes: Path = Path("data/dry_passes.csv"), splits: Path = Path("data/splits.csv")
) -> dict[str, DryPass]:
    """The locked dry_train passes by scene id, each with its allowed windows."""
    areas, blocked = sentinel.load_areas(), vn_test_bounds(splits)
    with passes.open(encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["set"] == "dry_train"]
    out = {}
    for r in rows:
        area = areas[r["area"]]
        scene = Scene(
            r["scene_id"],
            r["area"],
            datetime.fromisoformat(r["acquired"]),
            r["platform"],
            int(r["relative_orbit"]),
            tuple(r["items"].split(";")),
        )
        share = float(r["gfm_footprint_share"])
        out[scene.id] = DryPass(scene, area, train_windows(area, blocked), share)
    return out


def train_windows(area: Area, blocked: list[Box], size: int = 1024) -> list[tuple[int, int]]:
    """(row, col) of the dry_train tiles of an area: those touching no vn_test box."""
    if area.id not in TRAIN:
        raise ValueError(f"{area.id} is not a dry_train area")
    transform, (height, width) = sentinel.grid(area)
    keep = []
    # the last row and column are shifted back so the edge is used too
    for row in sorted({*range(0, height - size + 1, size), height - size}):
        for col in sorted({*range(0, width - size + 1, size), width - size}):
            x0, y1 = transform @ (col, row)
            x1, y0 = transform @ (col + size, row + size)
            w, s, e, n = transform_bounds(f"EPSG:{area.epsg}", "EPSG:4326", x0, y0, x1, y1)
            if not any(w < c and e > a and s < d and n > b for a, b, c, d in blocked):
                keep.append((row, col))
    return keep
