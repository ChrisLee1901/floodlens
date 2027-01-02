import tomllib
from pathlib import Path

import numpy as np
import pytest

from floodlens import preprocess
from floodlens.preprocess import make_input, normalize, to_db


def test_to_db():
    out = to_db(np.array([1.0, 0.01, 0.0, -32768.0, np.nan], dtype="float32"))
    np.testing.assert_allclose(out[:2], [0, -20], atol=1e-5)
    assert np.isnan(out[2:]).all()


def test_normalize_clips_scales_per_band_and_zeroes_nan():
    db = np.array([[[-100.0, 40.0, -10.586, np.nan]], [[-35.0, 5.0, -17.680, np.nan]]])
    out = normalize(db)
    vv = [(-35 + 10.586) / 4.651, (5 + 10.586) / 4.651, 0, 0]
    vh = [(-35 + 17.680) / 5.936, (5 + 17.680) / 5.936, 0, 0]
    np.testing.assert_allclose(out, [[vv], [vh]], atol=1e-5)
    assert out.dtype == np.float32


def test_make_input_channel_order_is_pre_then_post():
    # four distinct values: swapping pre/post or vv/vh changes the result
    pre = np.array([0.1, 0.01]).reshape(2, 1, 1)
    post = np.array([1.0, 0.001]).reshape(2, 1, 1)
    expected = [
        (-10 + 10.586) / 4.651,
        (-20 + 17.680) / 5.936,
        (0 + 10.586) / 4.651,
        (-30 + 17.680) / 5.936,
    ]
    out = make_input(pre, post)
    assert out.shape == (4, 1, 1) and out.dtype == np.float32
    np.testing.assert_allclose(out[:, 0, 0], expected, atol=1e-5)


def channel(name, lo, hi):
    return {"name": name, "min": lo, "max": hi}


DIFF = [channel("diff_vv", -10, 10), channel("z_vv", -5, 5)]


def stats(median_db, sd_db):
    """(4, 1, n) codes: the same median and sd for VV and VH."""
    median = preprocess.quantize(10 ** (np.asarray(median_db, "float32") / 10))
    sd = np.rint((np.asarray(sd_db) - 0.5) * 254 / 9.5 + 1).astype("uint8")
    return np.stack([median, median, sd, sd])[:, None]


def test_the_difference_is_post_minus_median_and_follows_a_shift_of_the_after_image():
    pre = np.full((2, 1, 2), 10 ** (-10 / 10))
    post = np.full((2, 1, 2), 10 ** (-16 / 10))
    layers = {"stats": stats([-10, -10], [2, 2])}
    out = make_input(pre, post, aux=layers, channels=DIFF)
    assert out.shape == (6, 1, 2) and out.dtype == np.float32
    np.testing.assert_array_equal(out[:4], make_input(pre, post))
    # -6 dB of -10..10 is -1.2; z = -6 / 2 = -3 of -5..5 is -1.2 as well
    np.testing.assert_allclose(out[4:], -1.2, atol=0.05)
    brighter = make_input(pre, post * 10**0.1, aux=layers, channels=DIFF)  # +1 dB
    np.testing.assert_allclose(brighter[4] - out[4], 4 / 20, atol=1e-5)


def test_z_is_clipped_at_5_and_missing_is_0():
    pre = np.full((2, 1, 3), 0.1)
    post = np.full((2, 1, 3), 10 ** (-30 / 10))
    post[:, :, 2] = np.nan  # no "after" image
    layers = {"stats": stats([-10, -10, -10], [0.5, 0.5, 0.5])}
    layers["stats"][:, :, 1] = 0  # no statistics
    out = make_input(pre, post, aux=layers, channels=DIFF)
    assert out[4, 0].tolist() == [-2, 0, 0] and out[5, 0].tolist() == [-2, 0, 0]


def test_land_cover_is_one_hot_and_slope_hand_and_optical_are_scaled():
    cover = [channel(n, 0, 1) for n in preprocess.COVER]
    more = [channel("slope", 0, 30), channel("hand", 0, 30), channel("b08", 0, 0.6)]
    static = np.array([[40, 10, 0], [1, 255, 0], [128, 1, 0]], "uint8")[:, None]
    optical = np.array([[9, 9, 9], [255, 1, 0], [9, 9, 9]], "uint8")[:, None]
    x = np.zeros((4, 1, 3), "float32")
    out = preprocess.aux_channels(x, {"static": static, "optical": optical}, cover + more)
    assert out[:5, 0, 0].tolist() == [2, -2, -2, -2, -2]  # cropland
    assert out[:5, 0, 1].tolist() == [-2, 2, -2, -2, -2]  # trees
    assert out[:, 0, 2].tolist() == [0] * 8  # missing everywhere
    np.testing.assert_allclose(out[5:, 0, :2], [[-2, 2], [4 * 127 / 254 - 2, -2], [2, -2]])


@pytest.mark.parametrize(
    "layers, name", [({}, "slope"), (None, "slope"), ({"static": np.zeros((3, 1, 1))}, "ndvi")]
)
def test_a_missing_layer_or_an_unknown_channel_raises(layers, name):
    x = np.ones((2, 1, 1))
    with pytest.raises(KeyError):
        make_input(x, x, aux=layers, channels=[channel(name, 0, 30)])


def test_uint8_round_trip_is_within_a_tenth_of_a_db_and_keeps_nodata():
    db = np.linspace(-35, 5, 1001, dtype="float32")
    linear = np.concatenate([10 ** (db / 10), [np.nan, 0.0]]).astype("float32")
    codes = preprocess.quantize(linear)
    assert codes.dtype == np.uint8 and codes[:-2].min() == 1 and codes.max() == 255
    assert (codes[-2:] == 0).all()
    back = preprocess.dequantize(codes)
    assert np.isnan(back[-2:]).all() and back.dtype == np.float32
    np.testing.assert_allclose(preprocess.to_db(back[:-2]), db, atol=0.1)
    # out of range is clipped, never turned into "no data"
    assert preprocess.quantize(np.array([1e-9, 1e3])).tolist() == [1, 255]


def straightforward(x, layers, channels):
    """aux_channels written out value by value: what the lookup tables must give."""

    def decode(codes, lo, hi):
        return lo + (codes.astype("float32") - 1) * (hi - lo) / 254

    out = []
    for c in channels:
        name, lo, hi = c["name"], c["min"], c["max"]
        codes = layers[preprocess.LAYER[name]]
        if name in preprocess.COVER:
            value, have = np.isin(codes[0], preprocess.COVER[name]), codes[0] > 0
        elif preprocess.LAYER[name] == "stats":
            pol = ("vv", "vh").index(name[-2:])
            post = x[2 + pol]
            value = post * preprocess.STD[pol] + preprocess.MEAN[pol]
            value = value - decode(codes[pol], *preprocess.DB_RANGE)
            have = (post != 0) & (codes[pol] > 0)
            if name.startswith("z_"):
                value = value / decode(codes[2 + pol], *preprocess.SD_RANGE)
                have &= codes[2 + pol] > 0
        else:
            optical = preprocess.OPTICAL_RANGES
            ranges = {"slope": preprocess.SLOPE_RANGE, "hand": preprocess.HAND_RANGE} | optical
            band = {"slope": 1, "hand": 2, "b03": 0, "b08": 1, "b11": 2}[name]
            value, have = decode(codes[band], *ranges[name]), codes[band] > 0
        scaled = 4 * (np.clip(value, lo, hi) - lo) / (hi - lo) - 2
        out.append(np.where(have, scaled, 0))
    return np.stack(out)


def test_the_lookup_tables_give_the_straightforward_values_for_every_code():
    groups = tomllib.loads(Path("configs/inputs.toml").read_text("utf-8"))
    channels = [c for group in groups.values() for c in group]
    rng = np.random.default_rng(0)
    every = np.arange(256, dtype="uint8").reshape(16, 16)
    bands = {"stats": 4, "static": 3, "optical": 3}
    for trial in range(4):
        layers = {
            name: np.stack([every if trial == 0 else rng.permutation(every.ravel()).reshape(16, 16)
                            for _ in range(k)])
            for name, k in bands.items()
        }  # fmt: skip
        x = rng.normal(0, 2, (4, 16, 16)).astype("float32")
        x[:, 0] = 0  # no image
        got = preprocess.aux_channels(x, layers, channels)
        assert got.dtype == np.float32
        np.testing.assert_allclose(got, straightforward(x, layers, channels), rtol=0, atol=1e-6)
        turned = {k: np.rot90(v, 1, axes=(1, 2))[:, :, ::-1] for k, v in layers.items()}
        spun = np.rot90(x, 1, axes=(1, 2))[:, :, ::-1]
        np.testing.assert_allclose(
            preprocess.aux_channels(spun, turned, channels),
            np.rot90(got, 1, axes=(1, 2))[:, :, ::-1],
            rtol=0,
            atol=1e-6,
        )
