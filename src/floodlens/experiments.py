"""Keep-or-drop rules for Phase 2B experiments (phase-2b-toi-uu.md)."""

import json
from pathlib import Path
from typing import Literal

import numpy as np

from floodlens.metrics import counted_events, flood_iou, macro_flood_iou

__all__ = ["compare", "counted_events", "mean_ci", "paired_event_ci", "verdict"]

MIN_GAIN = 0.01  # val_macro
DRY_LIMIT = 0.05  # dry_fp as a fraction
DRY_MAX_RISE = 0.01
EPS = 1e-9  # float noise must not decide a value sitting on a threshold


def mean_ci(
    diff: np.ndarray, n: int = 2000, seed: int = 0, level: float = 0.90
) -> tuple[float, float]:
    """Interval of the mean of `diff`, one value per activation, resampling the activations."""
    picks = np.random.default_rng(seed).integers(0, len(diff), (n, len(diff)))
    tail = 100 * (1 - level) / 2
    lo, hi = np.percentile(diff[picks].mean(axis=1), [tail, 100 - tail])
    return float(lo), float(hi)


def paired_event_ci(
    a: dict[str, np.ndarray],
    b: dict[str, np.ndarray],
    n: int = 2000,
    seed: int = 0,
    level: float = 0.90,
) -> tuple[float, float]:
    """Interval of val_macro(a) - val_macro(b), resampling the counted activations, paired.

    a is the new model, b the baseline; both cover the same activations and tiles.
    """
    # rows of a confusion matrix are the label, so equal row sums mean the same tiles
    if a.keys() != b.keys() or not all(
        np.array_equal(a[e].sum(axis=2), b[e].sum(axis=2)) for e in a
    ):
        raise ValueError("paired bootstrap needs the same activations and tiles")
    events = counted_events(a)
    if not events:
        raise ValueError("no activation has enough tiles and flood pixels to count")
    iou_a, iou_b = (
        np.array([flood_iou(m[e].sum(axis=0)) for e in events], dtype=float) for m in (a, b)
    )
    return mean_ci(iou_a - iou_b, n, seed, level)


def compare(new: Path, old: Path) -> dict:
    """Two val_per_tile.json on the tiles both have (a run with extra inputs may lack some).

    `events` are the activations counted after that cut, `fell_out` those counted in one of the
    full files and not after it; `diff` and `ci` are new minus old.
    """
    full = [json.loads(p.read_text("utf-8")) for p in (new, old)]
    both = sorted(full[0].keys() & full[1].keys())

    def by_event(tiles: dict, names: list[str]) -> dict[str, np.ndarray]:
        events: dict[str, list] = {}
        for name in names:
            events.setdefault(name.split("-")[0], []).append(tiles[name])
        return {e: np.array(m) for e, m in events.items()}

    a, b = (by_event(t, both) for t in full)
    before = {e for t in full for e in counted_events(by_event(t, list(t)))}
    scores = macro_flood_iou(a), macro_flood_iou(b)
    return {
        "tiles": len(both),
        "events": counted_events(a),
        "fell_out": sorted(before - set(counted_events(a))),
        "new": scores[0],
        "old": scores[1],
        "diff": scores[0] - scores[1],
        "ci": list(paired_event_ci(a, b)),
    }


def verdict(
    diff: float, ci: tuple[float, float], dry_fp_new: float, dry_fp_old: float
) -> Literal["keep", "drop"]:
    """diff and ci are new minus baseline; dry_fp values are fractions (0.05 = 5 %)."""
    if dry_fp_old <= DRY_LIMIT + EPS:
        dry_ok = dry_fp_new <= DRY_LIMIT + EPS and dry_fp_new - dry_fp_old <= DRY_MAX_RISE + EPS
    else:
        dry_ok = dry_fp_new <= dry_fp_old + EPS
    return "keep" if diff >= MIN_GAIN - EPS and ci[0] > EPS and dry_ok else "drop"
