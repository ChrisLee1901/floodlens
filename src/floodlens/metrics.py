"""Pixel metrics on class maps (floodlens.types.CLASSES)."""

from collections.abc import Sequence

import numpy as np

from floodlens.types import CLASSES

N = 4  # background, permanent, flood, seasonal
FLOOD = CLASSES["flood"]


def confusion(pred: np.ndarray, label: np.ndarray, ignore: int = CLASSES["nodata"]) -> np.ndarray:
    """4x4 pixel counts, rows = label, columns = prediction.

    Only the label decides which pixels are ignored; a prediction of 255 there raises.
    """
    keep = label != ignore
    p, t = pred[keep].astype("int64"), label[keep].astype("int64")
    if ((p < 0) | (p >= N) | (t < 0) | (t >= N)).any():
        raise ValueError("unknown class value in prediction or label")
    return np.bincount(t * N + p, minlength=N * N).reshape(N, N)


def flood_iou(c: np.ndarray) -> float | None:
    """IoU of the flood class; None when neither side has a flood pixel."""
    hit = c[FLOOD, FLOOD]
    union = c[FLOOD].sum() + c[:, FLOOD].sum() - hit
    return float(hit / union) if union else None


def counted_events(
    per_event: dict[str, np.ndarray], min_flood_px: int = 10_000, min_tiles: int = 3
) -> list[str]:
    """Sorted names of the events that count: `min_tiles` tiles, `min_flood_px` flood labels.

    Each value is a stack (n_tiles, 4, 4).
    """
    return sorted(
        name
        for name, tiles in per_event.items()
        if len(tiles) >= min_tiles and tiles[:, FLOOD].sum() >= min_flood_px
    )


def macro_flood_iou(
    per_event: dict[str, np.ndarray], min_flood_px: int = 10_000, min_tiles: int = 3
) -> float:
    """Mean over events of the flood IoU pooled within each (val_macro, rule 1 of Phase 2B).

    Events outside `counted_events` are left out; NaN when none counts.
    """
    scores = [
        flood_iou(per_event[e].sum(axis=0))
        for e in counted_events(per_event, min_flood_px, min_tiles)
    ]
    return float(np.mean(np.array(scores, dtype=float))) if scores else float("nan")


def bootstrap_ci(
    per_tile: Sequence[np.ndarray], n: int = 2000, seed: int = 0
) -> tuple[float, float] | None:
    """95% interval of the pooled flood IoU, resampling whole tiles."""
    if not per_tile:
        return None
    tiles = np.stack(per_tile)
    rng = np.random.default_rng(seed)
    scores = [
        flood_iou(tiles[rng.integers(0, len(tiles), len(tiles))].sum(axis=0)) for _ in range(n)
    ]
    defined = [s for s in scores if s is not None]
    if not defined:
        return None
    lo, hi = np.percentile(defined, [2.5, 97.5])
    return float(lo), float(hi)


def paired_bootstrap_ci(
    a: Sequence[np.ndarray], b: Sequence[np.ndarray], n: int = 2000, seed: int = 0
) -> tuple[float, float] | None:
    """95% interval of flood IoU(a) - IoU(b), both on the same resampled tiles."""
    if len(a) != len(b):
        raise ValueError(f"paired bootstrap needs the same tiles: {len(a)} and {len(b)}")
    if not a:
        return None
    x, y = np.stack(a), np.stack(b)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        pick = rng.integers(0, len(x), len(x))
        p, q = flood_iou(x[pick].sum(axis=0)), flood_iou(y[pick].sum(axis=0))
        if p is not None and q is not None:
            diffs.append(p - q)
    if not diffs:
        return None
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(lo), float(hi)
