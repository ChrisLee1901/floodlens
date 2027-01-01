import argparse
from datetime import UTC, date, datetime
from pathlib import Path

from floodlens import pipeline, production, sentinel


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="floodlens", description="Flood water maps for Vietnam from Sentinel-1 radar."
    )
    commands = parser.add_subparsers(dest="command")
    run = commands.add_parser("run", help="map every pass of one area between two days")
    run.add_argument("--area", required=True, help="id in configs/areas.toml")
    run.add_argument("--since", required=True, type=date.fromisoformat, help="YYYY-MM-DD")
    run.add_argument("--until", type=date.fromisoformat, help="YYYY-MM-DD, default today (UTC)")
    run.add_argument("--out", type=Path, default=Path("runs/live"))
    args = parser.parse_args(argv)
    if args.command != "run":
        parser.print_help()
        return

    areas = sentinel.load_areas()
    if args.area not in areas:
        parser.error(f"unknown area {args.area!r}, choose from: {', '.join(areas)}")
    area = areas[args.area]
    until = args.until or datetime.now(UTC).date()
    scenes = sentinel.find_scenes(area, args.since, until)
    if not scenes:
        print(f"no pass over {area.id} from {args.since} to {until}")
    model = production.load()
    broken = False
    for scene in scenes:
        try:
            r = pipeline.run_pass(area, scene, args.out, model)
        except Exception as e:  # one broken pass must not hide the others
            broken = True
            print(f"{scene.id} failed: {type(e).__name__}: {e}")
            continue
        km2 = "-" if r.flood_km2 is None else f"{r.flood_km2:.1f}"
        print(
            f"{r.scene_id} {r.status} {','.join(r.reasons)} flood_km2={km2} "
            f"seasonal_km2={'-' if r.seasonal_km2 is None else f'{r.seasonal_km2:.1f}'} "
            f"coverage={r.valid_fraction:.0%}"
        )
    if broken:
        raise SystemExit(1)
