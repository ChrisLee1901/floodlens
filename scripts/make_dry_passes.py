"""Write data/dry_passes.csv. Run once, before any prediction: the dates are locked by commit."""

import csv
from datetime import date
from pathlib import Path

from fetch_gfm import fetch

from floodlens import dry, sentinel
from floodlens.types import CLASSES, Area, Scene

OUT = Path("data/dry_passes.csv")
FIELDS = ("set", "area", "scene_id", "acquired", "platform", "relative_orbit", "items")
STATS = ("s1_coverage", "gfm_valid_share", "gfm_flood_share")


def check(scene: Scene, area: Area) -> dict:
    stats = {"s1_coverage": sentinel.coverage(scene, area), **dict.fromkeys(STATS[1:], 0.0)}
    if stats["s1_coverage"] >= dry.MIN_COVERAGE:  # GFM is only worth reading then
        try:
            flood = fetch(scene, area)
        except sentinel.ReadFailed as e:
            print(e)
        else:
            judged = flood != CLASSES["nodata"]
            stats["gfm_valid_share"] = float(judged.mean())
            stats["gfm_flood_share"] = float((flood == 1).sum() / max(judged.sum(), 1))
    print(scene.id, {k: round(v, 5) for k, v in stats.items()}, flush=True)
    return stats


def main() -> None:
    areas = sentinel.load_areas()
    rows = []
    for name, year, counts in (
        ("dry_train", dry.TRAIN_YEAR, dry.TRAIN),
        ("dry_eval", dry.EVAL_YEAR, dry.EVAL),
    ):
        for area_id, n in counts.items():
            area = areas[area_id]
            # from November, so January passes have an earlier one to pair with
            scenes = sentinel.find_scenes(area, date(year - 1, 11, 1), date(year, 6, 30))
            for scene, stats in dry.pick(scenes, year, n, lambda s, a=area: check(s, a)):
                rows.append(
                    {
                        "set": name,
                        "area": area_id,
                        "scene_id": scene.id,
                        "acquired": scene.acquired.isoformat(),
                        "platform": scene.platform,
                        "relative_orbit": scene.relative_orbit,
                        "items": ";".join(scene.items),
                        **{k: f"{stats[k]:.5f}" for k in STATS},
                    }
                )
    with OUT.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS + STATS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
