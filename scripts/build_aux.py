"""Build runs/prebuilt/aux-<area>-<year>.npz and record URL + SHA-256 in configs/prebuilt.toml.

    uv run python scripts/build_aux.py hue quang-nam --year 2026

A rerun resumes: every pass already read is cached in runs/cache/. Upload the files as assets of
the GitHub Release `aux-<area>` (never overwrite a published asset: the old hash stays valid).
"""

import argparse
import hashlib
import time
import tomllib

from floodlens import context, sentinel

URL = "https://github.com/ChrisLee1901/floodlens/releases/download/aux-{area}/aux-{area}-{year}.npz"


def record(area: str, year: int, sha256: str) -> None:
    old = context.CONFIG.read_text("utf-8") if context.CONFIG.exists() else ""
    entries = {(a, y): e["sha256"] for a, v in tomllib.loads(old).items() for y, e in v.items()}
    entries[area, str(year)] = sha256
    text = "# Prebuilt auxiliary layers, written by scripts/build_aux.py\n"
    for (a, y), digest in sorted(entries.items()):
        text += f'\n[{a}.{y}]\nurl = "{URL.format(area=a, year=y)}"\nsha256 = "{digest}"\n'
    context.CONFIG.write_text(text, "utf-8", newline="\n")


def main() -> None:
    areas = sentinel.load_areas()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("areas", nargs="*", default=list(areas))
    parser.add_argument("--year", type=int, nargs="+", required=True)
    args = parser.parse_args()
    for name in args.areas:
        for year in args.year:
            start = time.time()
            ctx = context.build(areas[name], year)
            path = context.save(areas[name], year, ctx)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            record(name, year, digest)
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
