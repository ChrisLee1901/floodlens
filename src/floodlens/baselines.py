"""Non-learned water masks. Inputs are (2, H, W) linear VV, VH; outputs are boolean (H, W)."""

import tomllib
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from floodlens.preprocess import DB_RANGE, to_db


def load_thresholds(path: Path = Path("configs/baseline.toml")) -> tuple[float, float]:
    """(vh_max, drop_min) in dB for change_rule."""
    rule = tomllib.loads(path.read_text("utf-8"))["change_rule"]
    return rule["vh_max"], rule["drop_min"]


def smooth_vh_db(image: np.ndarray) -> np.ndarray:
    """VH after a 5x5 mean on the linear scale, in dB. Missing pixels stay missing."""
    vh = image[1]
    valid = vh > 0

    def box(a: np.ndarray) -> np.ndarray:
        return sliding_window_view(np.pad(a, 2), (5, 5)).sum(axis=(-1, -2))

    total = box(np.where(valid, vh, 0).astype("float32"))
    count = box(valid.astype("float32"))
    return to_db(np.where(valid, total / np.maximum(count, 1), np.nan))


def change_rule(pre: np.ndarray, post: np.ndarray, vh_max: float, drop_min: float) -> np.ndarray:
    """Newly dark: VH below vh_max after, and at least drop_min dB lower than before.

    False also means "no image": the caller must apply the valid mask.
    """
    return darkened(smooth_vh_db(pre), smooth_vh_db(post), vh_max, drop_min)


def darkened(before: np.ndarray, after: np.ndarray, vh_max: float, drop_min: float) -> np.ndarray:
    """change_rule on images that are already smoothed, so a sweep smooths only once."""
    return (after < vh_max) & (before - after >= drop_min)


def otsu(post: np.ndarray) -> np.ndarray:
    """Water as the darker side of Otsu's threshold on smoothed VH.

    False also means "no image": the caller must apply the valid mask.
    """
    db = smooth_vh_db(post)
    values = np.clip(db[np.isfinite(db)], *DB_RANGE)
    if values.size == 0 or np.ptp(values) < 1e-3:
        return np.zeros(db.shape, dtype=bool)
    hist, edges = np.histogram(values, bins=256)
    centres = (edges[:-1] + edges[1:]) / 2
    below = np.cumsum(hist)[:-1]
    above = values.size - below
    low = np.cumsum(hist * centres)[:-1]
    high = (hist * centres).sum() - low
    between = below * above * (low / np.maximum(below, 1) - high / np.maximum(above, 1)) ** 2
    return db < edges[1:-1][np.argmax(between)]
