"""Build runs/prebuilt/aux-<area>-<key>.npz and record URL + SHA-256 in configs/prebuilt.toml.

    uv run python scripts/build_aux.py hue quang-nam --year 2026
    uv run python scripts/build_aux.py hue --stats 2026-12      # key stats-<orbit>-2026-12
    uv run python scripts/build_aux.py --merge <prebuilt.toml of a build job> ...

--stats: multi-date statistics for the passes of a month, every orbit (probe.yml runs it).
A rerun resumes: every pass already read is cached in runs/cache/. Upload the files as assets of
the GitHub Release `aux-<area>` (never overwrite a published asset: the old hash stays valid).
"""

import argparse
import hashlib
import time
import tomllib
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from floodlens import aux_layers, context, sentinel
from floodlens.types import Area

URL = "https://github.com/ChrisLee1901/floodlens/releases/download/aux-{area}/aux-{area}-{key}.npz"


def _entries(config: Path) -> dict[tuple[str, str], str]:
    text = config.read_text("utf-8") if config.exists() else ""
    return {(a, k): e["sha256"] for a, v in tomllib.loads(text).items() for k, e in v.items()}


def record(area: str, key: str, sha256: str) -> None:
    _write(_entries(context.CONFIG) | {(area, key): sha256})


def merge(configs: list[Path]) -> None:
    """Add the entries of build jobs; a known one stays, its asset is never overwritten."""
    new = {k: v for path in configs for k, v in _entries(path).items()}
    _write(new | _entries(context.CONFIG))


def _write(entries: dict[tuple[str, str], str]) -> None:
    text = "# Prebuilt auxiliary layers, written by scripts/build_aux.py\n"
    for (a, k), digest in sorted(entries.items()):
        text += f'\n[{a}.{k}]\nurl = "{URL.format(area=a, key=k)}"\nsha256 = "{digest}"\n'
    context.CONFIG.write_text(text, "utf-8", newline="\n")


def month(text: str) -> date:
    return date.fromisoformat(f"{text}-01")


def build_stats(area: Area, before: date) -> None:
    """The statistics for the passes of the month `before`, for every orbit that has them."""
    if before - timedelta(days=aux_layers.MIN_GAP) >= datetime.now(UTC).date():
        # published assets are never replaced: one built early would lack its last passes for good
        raise SystemExit(f"the window of {before:%Y-%m} is not over")
    past = sentinel.find_scenes(area, before - timedelta(days=aux_layers.DAYS), before)
    for orbit in sorted({s.relative_orbit for s in past}):
        start = time.time()
        try:
            path = aux_layers.save_stats(area, orbit, before)
        except context.MissingAux as e:  # a live run finds no entry: the rule, aux_missing
            print(e, flush=True)
            continue
        digest = context._sha256(path)
        record(area.id, aux_layers.stats_key(orbit, before), digest)
        size = path.stat().st_size / 1e6
        print(f"{path.name}: {time.time() - start:.0f} s, {size:.1f} MB, {digest}", flush=True)


def main() -> None:
    areas = sentinel.load_areas()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("areas", nargs="*", default=list(areas))
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--year", type=int, nargs="+")
    what.add_argument("--stats", type=month, metavar="YYYY-MM", nargs="+")
    what.add_argument("--merge", type=Path, nargs="+")
    args = parser.parse_args()
    if args.merge:
        return merge(args.merge)
    for name in args.areas:
        for before in args.stats or ():
            build_stats(areas[name], before)
        for year in args.year or ():
            start = time.time()
            ctx = context.build(areas[name], year)
            path = context.save(areas[name], year, ctx)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            record(name, str(year), digest)
            crop = ctx.cropland.sum() / 10_000
            months = {
                m: round(float((ctx.seasonal[i] & ctx.cropland).sum()) / 10_000, 1)
                for i, m in enumerate(context.SEASON_MONTHS)
            }
            print(
                f"{name} {year}: {time.time() - start:.0f} s, {path.stat().st_size / 1e6:.1f} MB, "
                f"cropland {crop:.1f} km2, seasonal cropland by month {months}, sha256 {digest}",
                flush=True,
            )


if __name__ == "__main__":
    main()
