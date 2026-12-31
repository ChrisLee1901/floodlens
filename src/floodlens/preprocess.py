"""The one preprocessing used by training, live runs and web samples. Input: linear backscatter."""

import numpy as np

# GEOID-Flood s1rtc statistics, order (VV, VH)
MEAN = np.array([-10.586, -17.680], dtype="float32").reshape(2, 1, 1)
STD = np.array([4.651, 5.936], dtype="float32").reshape(2, 1, 1)
# WorldCover 2021 classes of the one-hot land cover channels; missing (0) is in none
COVER = {
    "cropland": (40,),
    "trees": (10,),
    "urban": (50,),
    "wetland_water": (80, 90, 95),
    "other": (20, 30, 60, 70, 100),
}
DB_RANGE = (-35.0, 5.0)


def to_db(linear: np.ndarray) -> np.ndarray:
    """dB; NaN where the value is missing or not positive (never -inf)."""
    with np.errstate(invalid="ignore"):
        valid = np.where(linear > 0, linear, np.nan).astype("float32")
    return 10 * np.log10(valid)


def normalize(db: np.ndarray) -> np.ndarray:
    """(2, H, W) dB -> clipped, standardised float32 with NaN as 0."""
    return np.nan_to_num((np.clip(db, *DB_RANGE) - MEAN) / STD, nan=0.0).astype("float32")


def make_input(pre: np.ndarray, post: np.ndarray, aux: np.ndarray | None = None) -> np.ndarray:
    """(4+K, H, W): pre_vv, pre_vh, post_vv, post_vh, then the already scaled aux channels."""
    parts = [normalize(to_db(pre)), normalize(to_db(post))]
    if aux is not None:
        parts.append(np.nan_to_num(aux, nan=0.0).astype("float32"))
    return np.concatenate(parts)


# tiles are stored as uint8: 0 = no data, 1..255 evenly spread over DB_RANGE (0.16 dB apart)
_LINEAR = np.concatenate([[np.nan], 10 ** (np.linspace(*DB_RANGE, 255) / 10)]).astype("float32")


def quantize(linear: np.ndarray) -> np.ndarray:
    """Linear backscatter -> uint8 codes; values outside DB_RANGE are clipped."""
    lo, hi = DB_RANGE
    codes = np.rint((np.clip(to_db(linear), lo, hi) - lo) * 254 / (hi - lo)) + 1
    return np.nan_to_num(codes, nan=0).astype("uint8")


def dequantize(codes: np.ndarray) -> np.ndarray:
    """uint8 codes -> linear backscatter, NaN for no data."""
    return _LINEAR[codes]
