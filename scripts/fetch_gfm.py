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
ASSET = "ensemble_flood_extent"  # 0 dry, 1 flood, 255 no data


def _hrefs(scene: Scene, area: Area) -> list[str]:
    """GFM tiles of the same pass: its items start with the S1 slices."""
    start, end = scene.acquired - timedelta(minutes=2), scene.acquired + timedelta(minutes=5)

    def run():
        client = Client.open(STAC, timeout=60)
        window = f"{start:%Y-%m-%dT%H:%M:%SZ}/{end:%Y-%m-%dT%H:%M:%SZ}"
        items = client.search(collections=["GFM"], bbox=area.bbox, datetime=window).items()
        return [i.assets[ASSET].href for i in items]

    return sentinel._retry(run)


def fetch(scene: Scene, area: Area) -> np.ndarray:
    """(H, W) uint8: 1 flood, 0 not flooded, 255 GFM says nothing. Cached."""
    path = sentinel._cache_path(scene, area, "gfm.npz")
    if path.exists():
        with np.load(path) as f:
            return f["flood"]
    hrefs = _hrefs(scene, area)
    if not hrefs:
        raise sentinel.ReadFailed(f"read_failed: no GFM item for {scene.id}")
    transform, shape = sentinel.grid(area)
    out = np.full(shape, np.nan, dtype="float32")
    for href in hrefs:  # flood wins where tiles overlap
        out = np.fmax(out, sentinel._read(href, area.epsg, transform, shape, Resampling.nearest))
    result = np.where(np.isnan(out), CLASSES["nodata"], out).astype("uint8")
    sentinel._write_cache(path, lambda f: np.savez_compressed(f, flood=result))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("area")
    parser.add_argument("day", type=date.fromisoformat)
    args = parser.parse_args()
    area = sentinel.load_areas()[args.area]
    for scene in sentinel.find_scenes(area, args.day, args.day):
        flood = fetch(scene, area)
        seen = flood != CLASSES["nodata"]
        km2 = (flood == 1).sum() / 10_000
        print(f"{scene.id}: {km2:.1f} km2 flood, GFM covers {seen.mean():.0%} of the grid")


if __name__ == "__main__":
    main()
