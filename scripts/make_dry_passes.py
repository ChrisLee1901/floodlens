"""Write data/dry_passes.csv. Run once, before any prediction: the dates are locked by commit."""

import csv
from datetime import date
from pathlib import Path

from fetch_gfm import NoGfmItem, fetch

from floodlens import dry, sentinel
from floodlens.types import CLASSES, Area, Scene

OUT = Path("data/dry_passes.csv")
REJECTED = Path("data/dry_rejected.csv")
FIELDS = ("set", "area", "scene_id", "acquired", "platform", "relative_orbit", "items")
STATS = ("s1_coverage", "gfm_footprint_share", "gfm_valid_share", "gfm_flood_share")


def check(scene: Scene, area: Area) -> dict:
    stats = {**dict.fromkeys(STATS, 0.0), "s1_coverage": sentinel.coverage(scene, area)}
    if stats["s1_coverage"] >= dry.MIN_COVERAGE:  # GFM is only worth reading then
        try:
            flood, footprint = fetch(scene, area)
        except NoGfmItem as e:  # any other failure stops the run: it must not change the dates
            print(e)
        else:
            judged = flood != CLASSES["nodata"]
            stats["gfm_footprint_share"] = float(footprint.mean())
            stats["gfm_valid_share"] = float(judged.sum() / max(footprint.sum(), 1))
            stats["gfm_flood_share"] = float((flood == 1).sum() / max(judged.sum(), 1))
    print(scene.id, {k: round(v, 5) for k, v in stats.items()}, flush=True)
    return stats


def _row(name: str, area_id: str, scene: Scene, stats: dict) -> dict:
    return {
        "set": name,
        "area": area_id,
        "scene_id": scene.id,
        "acquired": scene.acquired.isoformat(),
        "platform": scene.platform,
        "relative_orbit": scene.relative_orbit,
        "items": ";".join(scene.items),
        **{k: f"{stats[k]:.5f}" for k in STATS},
    }


def _write(path: Path, fields: tuple[str, ...], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    areas = sentinel.load_areas()
    rows, rejected = [], []
    for name, year, counts in (
        ("dry_train", dry.TRAIN_YEAR, dry.TRAIN),
        ("dry_eval", dry.EVAL_YEAR, dry.EVAL),
    ):
        for area_id, n in counts.items():
            area = areas[area_id]
            # from November, so January passes have an earlier one to pair with
            scenes = sentinel.find_scenes(area, date(year - 1, 11, 1), date(year, 6, 30))
            checked: list[tuple[Scene, dict]] = []

            def run(scene: Scene, area: Area = area, checked: list = checked) -> dict:
                stats = check(scene, area)
                checked.append((scene, stats))
                return stats

            rows += [_row(name, area_id, *x) for x in dry.pick(scenes, year, n, run)]
            rejected += [
                {**_row(name, area_id, scene, stats), "reason": reason}
                for scene, stats in checked
                if (reason := dry.rejection(stats))
            ]
    _write(OUT, FIELDS + STATS, rows)
    _write(REJECTED, FIELDS + STATS + ("reason",), rejected)


if __name__ == "__main__":
    main()
