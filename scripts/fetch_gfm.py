"""GFM (Copernicus Global Flood Monitoring) flood layer for a Sentinel-1 pass, on the area's grid.

Anonymous STAC at EODC; terms of use in data/README.md.

    uv run python scripts/fetch_gfm.py hue 2025-11-07
"""

import argparse
from datetime import date, timedelta

import numpy as np
from pystac_client import Client
from rasterio.warp import Resampling

from floodlens import sentinel
from floodlens.types import CLASSES, Area, Scene

STAC = "https://stac.eodc.eu/api/v1"
# flood: 0 no flood, 1 flood, 255 no data. exclusion: 1 = GFM does not assess the pixel, yet
# the flood layer still says 0 there
ASSETS = ("ensemble_flood_extent", "exclusion_mask")


class NoGfmItem(sentinel.ReadFailed):
    """GFM has nothing for this pass (the only error that may skip a date)."""


def _hrefs(scene: Scene, area: Area) -> list[tuple[str, str]]:
    """GFM tiles of the same pass: its items start with the S1 slices."""
    start, end = scene.acquired - timedelta(minutes=2), scene.acquired + timedelta(minutes=5)

    def run():
        client = Client.open(STAC, timeout=60)
        window = f"{start:%Y-%m-%dT%H:%M:%SZ}/{end:%Y-%m-%dT%H:%M:%SZ}"
        items = client.search(collections=["GFM"], bbox=area.bbox, datetime=window).items()
        return [(i.assets[ASSETS[0]].href, i.assets[ASSETS[1]].href) for i in items]

    return sentinel._retry(run)


def fetch(scene: Scene, area: Area) -> tuple[np.ndarray, np.ndarray]:
    """(flood, footprint), both (H, W). Cached.

    flood: uint8 1 flood, 0 not flooded, 255 not judged (no data, or excluded by GFM).
    footprint: bool, where the GFM layer has data at all.
    """
    path = sentinel._cache_path(scene, area, "gfm.npz", *ASSETS)
    if path.exists():
        with np.load(path) as f:
            return f["flood"], f["footprint"]
    hrefs = _hrefs(scene, area)
    if not hrefs:
        raise NoGfmItem(f"read_failed: no GFM item for {scene.id}")
    transform, shape = sentinel.grid(area)
    out = np.full(shape, np.nan, dtype="float32")
    footprint = np.zeros(shape, dtype=bool)
    for tile in hrefs:  # flood wins where tiles overlap
        flood, excluded = (
            sentinel._read(h, area.epsg, transform, shape, Resampling.nearest) for h in tile
        )
        footprint |= np.isfinite(flood)
        out = np.fmax(out, np.where(excluded == 1, np.nan, flood))
    result = np.where(np.isnan(out), CLASSES["nodata"], out).astype("uint8")
    sentinel._write_cache(path, lambda f: np.savez_compressed(f, flood=result, footprint=footprint))
    return result, footprint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("area")
    parser.add_argument("day", type=date.fromisoformat)
    args = parser.parse_args()
    area = sentinel.load_areas()[args.area]
    for scene in sentinel.find_scenes(area, args.day, args.day):
        flood, footprint = fetch(scene, area)
        judged = (flood != CLASSES["nodata"]).sum() / max(footprint.sum(), 1)
        km2 = (flood == 1).sum() / 10_000
        print(f"{scene.id}: {km2:.1f} km2 flood, GFM judged {judged:.0%} of its footprint")


if __name__ == "__main__":
    main()
