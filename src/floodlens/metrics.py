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
