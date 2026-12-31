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
# what the uint8 codes 1..255 of the extra layers (aux_layers) span
SD_RANGE = (0.5, 10.0)  # dB; the lower end is the floor of the z-score
SLOPE_RANGE = (0.0, 30.0)  # degrees
HAND_RANGE = (0.0, 30.0)  # metres above the nearest drainage
OPTICAL_RANGES = {"b03": (0.0, 0.3), "b08": (0.0, 0.6), "b11": (0.0, 0.5)}  # reflectance
# channel of configs/inputs.toml -> the stored layer it is computed from
LAYER = (
    dict.fromkeys(("diff_vv", "diff_vh", "z_vv", "z_vh"), "stats")
    | dict.fromkeys((*COVER, "slope", "hand"), "static")
    | dict.fromkeys(OPTICAL_RANGES, "optical")
)


def to_db(linear: np.ndarray) -> np.ndarray:
    """dB; NaN where the value is missing or not positive (never -inf)."""
    with np.errstate(invalid="ignore"):
        valid = np.where(linear > 0, linear, np.nan).astype("float32")
    return 10 * np.log10(valid)


def normalize(db: np.ndarray) -> np.ndarray:
    """(2, H, W) dB -> clipped, standardised float32 with NaN as 0."""
    return np.nan_to_num((np.clip(db, *DB_RANGE) - MEAN) / STD, nan=0.0).astype("float32")


def _decoded(codes: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """The values of codes 1..255 spread evenly over lo..hi; code 0 is for the caller to mask."""
    return lo + (codes.astype("float32") - 1) * ((hi - lo) / 254)


def aux_channels(x: np.ndarray, layers: dict[str, np.ndarray], channels: list[dict]) -> np.ndarray:
    """(K, H, W) float32 in -2..2, 0 where missing, one per entry {name, min, max} of `channels`.

    x is the (4, H, W) model input, augmented or not: differences are taken from its "after" image.
    layers is {layer: (bands, H, W) codes} of `aux_layers`.
    """
    out = []
    for channel in channels:
        name, lo, hi = channel["name"], channel["min"], channel["max"]
        codes = layers[LAYER[name]]
        if name in COVER:
            value, have = np.isin(codes[0], COVER[name]), codes[0] > 0
        elif LAYER[name] == "stats":  # bands: median VV, VH, standard deviation VV, VH
            pol = ("vv", "vh").index(name[-2:])
            value = x[2 + pol] * STD[pol] + MEAN[pol] - _decoded(codes[pol], *DB_RANGE)
            have = (x[2 + pol] != 0) & (codes[pol] > 0)
            if name.startswith("z_"):
                value = value / _decoded(codes[2 + pol], *SD_RANGE)
                have &= codes[2 + pol] > 0
        elif name in OPTICAL_RANGES:
            band = codes[list(OPTICAL_RANGES).index(name)]
            value, have = _decoded(band, *OPTICAL_RANGES[name]), band > 0
        else:
            band = codes[1 if name == "slope" else 2]
            value = _decoded(band, *(SLOPE_RANGE if name == "slope" else HAND_RANGE))
            have = band > 0
        scaled = 4 * (np.clip(value, lo, hi) - lo) / (hi - lo) - 2
        out.append(np.where(have, scaled, 0).astype("float32"))
    return np.stack(out)


def make_input(
    pre: np.ndarray,
    post: np.ndarray,
    *,
    aux: dict[str, np.ndarray] | None = None,
    channels: list[dict] | tuple = (),
) -> np.ndarray:
    """(4+K, H, W): pre_vv, pre_vh, post_vv, post_vh, then the K `channels` made from the layers
    `aux` (see aux_channels)."""
    x = np.concatenate([normalize(to_db(pre)), normalize(to_db(post))])
    if channels:
        x = np.concatenate([x, aux_channels(x, aux or {}, list(channels))])
    return x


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
