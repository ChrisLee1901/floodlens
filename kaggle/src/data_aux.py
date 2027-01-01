"""Build the extra input layers of Phase 2B (CPU notebook), one PART per run.

Each layer is <layer>/<split> with the tile names of `data`, for exactly the tiles `data` holds. A
tile whose layer is missing is reported in aux_report.json and never written; a network error is not
"missing": it is read again, also by the next session.
"""

import json
import os
import shutil
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path

import numpy as np
from session import COMMIT, Session, find, need, session_age, work_dir

import data
from floodlens import aux_layers, context
from floodlens.types import Area, Scene

BANDS = {"stats": 4, "passes": 4, "static": 3, "optical": 3}
DATED = {"stats", "optical"}  # made for the pass of the tile
# part: (layers written, {split: (first, stop) of data.split_tiles()}); dry_train is always whole
PARTS = {
    "timing": (("stats", "passes"), {"train": (0, 1000)}),  # 48 of them
    "stats_train": (("stats", "passes"), {"train": (0, 1000)}),
    "stats_val": (("stats", "passes"), {"val": (0, None), "dry_train": (0, None)}),
    "static_train": (("static",), {"train": (0, 1000)}),
    "static_val": (("static",), {"val": (0, None), "dry_train": (0, None)}),
    "optical_train": (("optical",), {"train": (0, 1000)}),
    "optical_val": (("optical",), {"val": (0, None), "dry_train": (0, None)}),
    # the train tiles after the screens', for the confirmations on all 3,000
    "stats_train_rest": (("stats", "passes"), {"train": (1000, None)}),
    "static_train_rest": (("static",), {"train": (1000, None)}),
    "stats_extra": (("stats", "passes"), {"train_extra": (0, None)}),  # E1, on data_extra
}
WORKERS = 16  # tiles read at once; 2.5 s per tile in the timing run (ac9a460)
OPTICAL_WORKERS = 8  # 16 files per MGRS tile each; Planetary Computer refuses too many requests
COVERED = 0.9  # share of the pixels with both S1 images that a dated layer must have
STEP, GROUP, LEVELS = 17, 16, (4, 8, 16)  # timing: every STEPth tile, GROUP tiles per level
PROJECTED = (851, 620, 1704)  # tiles: screening `train`, `val`, the rest of `train`
USED: dict[str, dict] = {}  # tile or dry pass -> the dates its statistics came from


def _layers_of(layers: tuple[str, ...], split: str) -> list[str]:
    # `val` never trains, so its single passes would never be read
    return [name for name in layers if not (name == "passes" and split == "val")]


def _read(layers: list[str], area: Area, scene: Scene | None, skip, key: str) -> np.ndarray:
    """(bands, H, W) of all `layers` on the area; the dates used go to USED[key]."""
    if scene:
        before = aux_layers.month_start(scene)
        # recorded first: a tile whose layer is missing must be auditable too
        USED[key] = {"before": f"{before}", "after": scene.id}
        if "stats" in layers:
            orbit = scene.relative_orbit
            passes = aux_layers.reference_passes(area, orbit, before, aux_layers.DAYS)
            USED[key]["passes"] = [s.id for s in passes]
        if "optical" in layers:
            USED[key]["scenes"] = [i["id"] for i in aux_layers.optical_scenes(area, before)]
    try:
        out = aux_layers.load_aux([n for n in layers if n != "passes"], area, scene)
    except context.MissingAux as e:  # an answer, not a fault of the network
        raise data.BadTile(str(e)) from e
    if "passes" in layers:
        assert scene  # only the static parts have none
        out["passes"] = aux_layers.single_passes(area, scene, skip)
    return np.concatenate([out[n] for n in layers])


def read_tile(layers: tuple[str, ...], tile: str) -> np.ndarray:
    """(bands, H, W) of one `train` or `val` tile; GEOID's own "before" day is no single pass."""
    _, area, cut = data._place(tile)
    try:
        scene = skip = None
        if DATED & set(layers):
            scene = data._same_pass(area, "post")[0]
        if "passes" in layers:
            skip = data._day(data._catalog()[tile]["pre"][0])
        return _read(list(layers), area, scene, skip, tile)[cut]
    finally:
        data._forget(tile)


def read_dry(layers: tuple[str, ...], pass_id: str) -> np.ndarray:
    """(windows, bands, H, W): computed on the area, then cut like data.dry_pass."""
    p = data._dry_passes()[pass_id]
    try:
        scene = p.scene if DATED & set(layers) else None
        full = _read(list(layers), p.area, scene, None, pass_id)
    finally:
        data._forget(p.area.id)
    size = data.SIZE
    return np.stack([full[..., r : r + size, c : c + size] for r, c in p.windows])


def _size(folder: Path) -> int:
    return sum(p.stat().st_size for p in folder.iterdir())


def build_split(
    split: str,
    units: dict[str, tuple[str, ...]],
    layers: list[str],
    read: Callable[[str], np.ndarray],
    work: Path,
    tiles_dir: Path,
    session: Session,
    missing: dict[str, str],
    workers: int,
) -> tuple[dict[str, str], dict[str, str]]:
    """Add the tiles of `units` (one tile, or the windows of a dry pass) that are neither written
    nor `missing`; fills `missing`. Returns (network errors left, unexpected errors)."""
    for layer in layers:
        (work / layer).mkdir(parents=True, exist_ok=True)
        data.write_split(split, {}, work / layer)
    done = data.stored_names(split, work / layers[0]) | set(missing)
    have = data.stored_names(split, tiles_dir)  # `data` dropped some windows of dry passes
    todo = [u for u, names in units.items() if not set(names) & have <= done]
    valid = data.stored_valid(split, tiles_dir, [n for u in todo for n in units[u]])

    def keep(got: dict[str, np.ndarray]) -> None:
        good: dict[str, np.ndarray] = {}
        for unit, array in got.items():
            stacks = array if split == "dry_train" else array[None]
            for name, stack in zip(units[unit], stacks, strict=True):
                if name not in valid:  # a window `data` dropped
                    continue
                share = 1.0  # a static layer with holes is a tile: open sea has no land cover
                if layers[0] in DATED:  # its bands come first
                    has = (stack[: BANDS[layers[0]]] > 0).all(axis=0)
                    share = (has & valid[name]).sum() / max(valid[name].sum(), 1)
                if share < COVERED:
                    missing[name] = f"BadTile: {layers[0]} on {share:.0%} of the image"
                else:
                    good[name] = stack
        at = 0
        for layer in layers:
            bands = slice(at, at + BANDS[layer])
            data.write_split(split, {n: a[bands] for n, a in good.items()}, work / layer)
            at = bands.stop

    broken: dict[str, str] = {}
    left = data.read_split(todo, read, session, set(), broken, keep, workers)
    # any other BadTile (catalogue, label, grid) is a fault for a tile `data` holds: never dropped
    bugs = {u: why for u, why in broken.items() if not why.startswith("BadTile: aux_missing")}
    for unit, why in broken.items():
        if unit not in bugs:
            missing |= {name: why for name in units[unit] if name in valid}
    return left, bugs


def _received() -> int | None:
    """Bytes this machine has received, where the system says (Linux)."""
    try:
        lines = Path("/proc/net/dev").read_text().splitlines()[2:]
    except OSError:
        return None
    pairs = (line.split(":") for line in lines)
    return sum(int(rest.split()[0]) for name, rest in pairs if name.strip() != "lo")


def timing(layers: list[str], tiles: list[str], work: Path) -> list[dict]:
    """Read GROUP tiles at each level of LEVELS and project the parts from it."""
    out = []
    for i, workers in enumerate(LEVELS):
        group = tiles[i * GROUP : (i + 1) * GROUP]
        if not group:
            break
        net, cpu, began = _received(), sum(os.times()[:4]), time.monotonic()
        got, errors = data.read_all(group, partial(read_tile, tuple(layers)), workers)
        wall = max(time.monotonic() - began, 1e-9)
        cpu = sum(os.times()[:4]) - cpu
        mb = {}
        at = 0
        for layer in layers:
            folder = work / layer / str(workers)
            folder.mkdir(parents=True, exist_ok=True)
            bands = slice(at, at + BANDS[layer])
            data.write_split("train", {n: a[bands] for n, a in got.items()}, folder)
            mb[layer] = round(_size(folder) / 1e6 / max(len(got), 1), 6)
            at = bands.stop
            shutil.rmtree(folder)
        per_tile = wall / len(group)
        row = {
            "workers": workers,
            "tiles": len(group),
            "s_per_tile": round(per_tile, 2),
            "cpu_share": round(cpu / wall / (os.cpu_count() or 1), 2),
            "net_mb_per_tile": None
            if net is None
            else round(((_received() or net) - net) / 1e6 / len(group), 1),
            "errors": errors,
            "mb_per_tile": mb,
            "hours": {str(n): round(per_tile * n / 3600, 2) for n in PROJECTED},
        }
        print(row, flush=True)
        out.append(row)
    return out


def main(
    part: str,
    work: Path | None = None,
    tiles_dir: Path | None = None,
    previous: Path | None = None,
) -> dict:
    layers, splits = PARTS[part]
    job = f"aux_{part}"
    work = work or work_dir(job)
    work.mkdir(parents=True, exist_ok=True)
    tiles_dir = tiles_dir or need("data_extra" if "train_extra" in splits else "data")
    previous = previous or find(job)
    before = json.loads((previous / "progress.json").read_text("utf-8")) if previous else {}
    if before.get("finished", True):
        previous = None  # nothing to go on from
    number = before["session"] + 1 if previous else 1
    session = Session(work, job, elapsed0=session_age(), number=number)

    wanted: dict[str, dict[str, tuple[str, ...]]] = {}  # split -> unit -> its tile names
    for split, (first, stop) in splits.items():
        stored = data.stored_names(split, tiles_dir)
        if split == "dry_train":
            passes = data._dry_passes().items()
            wanted[split] = {i: tuple(p.names) for i, p in passes if set(p.names) & stored}
        else:
            names = data.split_tiles(split)[first:stop]
            wanted[split] = {n: (n,) for n in names if n in stored}
    if part == "timing":
        chosen = list(wanted["train"])[::STEP][: GROUP * len(LEVELS)]
        wanted = {"train": {n: (n,) for n in chosen}}
    grids = [n for split, units in wanted.items() if split != "dry_train" for n in units]
    if grids:
        data.download(grids, layers=("label", "validity"))
        data._catalog()  # once: the reading threads must not all write the file
    print(f"{len(grids)} tile grids after {session.elapsed():.0f} s", flush=True)

    report: dict = {"commit": COMMIT, "part": part, "splits": {}, "tiles": {}}
    if part == "timing":
        report["timing"] = timing(list(layers), list(wanted["train"]), work)
        report["tiles"] = USED
        (work / "aux_report.json").write_text(json.dumps(report, indent=1), "utf-8")
        session.write(finished=True)
        return report

    old = {}
    if previous:
        old = json.loads((previous / "aux_report.json").read_text("utf-8"))
        report["tiles"] = old["tiles"]
    if previous != work:  # equal only in a local rerun, whose tiles are already there
        for layer in layers:
            shutil.rmtree(work / layer, ignore_errors=True)
            if previous:
                shutil.copytree(previous / layer, work / layer)
    left: dict[str, str] = {}
    bugs: dict[str, str] = {}
    for split, units in wanted.items():
        kept = _layers_of(layers, split)
        dry = split == "dry_train"
        missing = dict(old["splits"][split]["missing"]) if old else {}
        read = partial(read_dry if dry else read_tile, tuple(kept))
        # dry passes one at a time: each holds a whole area
        workers = OPTICAL_WORKERS if "optical" in layers else WORKERS
        more, bad = build_split(
            split, units, kept, read, work, tiles_dir, session, missing, 1 if dry else workers
        )
        left |= more
        bugs |= bad
        stored = data.stored_names(split, tiles_dir)
        total = sum(n in stored for names in units.values() for n in names)
        report["splits"][split] = {
            "wanted": total,
            "built": len(data.stored_names(split, work / kept[0])),
            "missing": missing,
            "missing_share": round(len(missing) / max(total, 1), 4),
        }
        print(f"{split}: {report['splits'][split]['built']}/{total} tiles, {len(missing)} missing, "
              f"{session.elapsed():.0f} s", flush=True)  # fmt: skip
    report["tiles"] |= USED
    built = sum(e["built"] for e in report["splits"].values())
    report["mb_per_tile"] = {
        layer: round(_size(work / layer) / 1e6 / max(built, 1), 3) for layer in layers
    }
    report["hours"] = round(session.elapsed() / 3600, 3)
    text = json.dumps(report, indent=1)
    (work / "aux_report.json").write_text(text, "utf-8")
    # resuming the same code would only fail again: an "error" makes scripts/kaggle_run.py stop
    failed = before.get("left", {})
    stuck = [
        u
        for u, why in left.items()
        if why.startswith("ReadFailed") and failed.get(u, "").startswith("ReadFailed")
    ]
    errors = [f"unreadable in two sessions: {stuck}"] if stuck else []
    errors += [f"not a missing layer: {dict(list(bugs.items())[:5])}"] if bugs else []
    if left or bugs:
        print(f"UNFINISHED: {left | bugs}", flush=True)
    error = {"error": "; ".join(errors)} if errors else {}
    session.write(finished=not left and not bugs, left=left, **error)
    return json.loads(text)


if __name__ == "__main__":
    main(os.environ["FLOODLENS_PART"])
