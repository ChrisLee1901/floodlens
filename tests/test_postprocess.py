import hashlib
from datetime import date

import numpy as np
import pytest

from floodlens.context import Context
from floodlens.postprocess import load_config, postprocess

SHAPE = (40, 40)
JULY, NOVEMBER = date(2026, 7, 1), date(2026, 11, 1)


def ctx(**layers):
    base: dict[str, np.ndarray] = {
        k: np.zeros(SHAPE, dtype=bool) for k in ("permanent", "cropland", "seasonal")
    }
    base["slope"] = np.zeros(SHAPE, dtype="uint8")
    # one 2-D mask given by a test counts for every month
    often_dark = layers.pop("seasonal", base["seasonal"])
    base["seasonal"] = np.broadcast_to(often_dark, (9, *SHAPE))
    return Context(**{**base, **layers})


def block(rows, cols):
    m = np.zeros(SHAPE, dtype=bool)
    m[rows, cols] = True
    return m


def prob(flood=None, permanent=None):
    p = np.zeros((3, *SHAPE), dtype="float32")
    if flood is not None:
        p[2][flood] = 0.9
    if permanent is not None:
        p[1][permanent] = 0.9
    p[0] = 1 - p[1] - p[2]
    return p


def run(p, c=None, day=NOVEMBER, valid=None, **kw):
    valid = np.ones(SHAPE, dtype=bool) if valid is None else valid
    return postprocess(p, c or ctx(), day, valid, **kw)


BIG = block(slice(0, 10), slice(0, 10))  # 1 ha


def test_flood_stays_flood():
    out = run(prob(flood=BIG))
    assert out.dtype == np.uint8
    assert np.array_equal(out, np.where(BIG, 2, 0))


def test_permanent_water_is_class_1():
    river = block(slice(0, 10), slice(0, 5))
    out = run(prob(flood=BIG), ctx(permanent=river))
    assert (out[river] == 1).all() and (out[BIG & ~river] == 2).all()


def test_steep_slope_is_background():
    slope = np.where(block(slice(0, 10), slice(0, 4)), 6, 5).astype("uint8")
    out = run(prob(flood=BIG), ctx(slope=slope))
    assert (out[:10, :4] == 0).all() and (out[:10, 4:10] == 2).all()


@pytest.mark.parametrize("cols, expected", [(7, 0), (10, 2)])  # 49 and 70 pixels of 100 m2
def test_clusters_under_half_a_hectare_are_dropped(cols, expected):
    water = block(slice(0, 7), slice(0, cols))
    assert (run(prob(flood=water))[water] == expected).all()


def test_fringe_of_a_river_is_not_a_small_cluster():
    river = block(slice(0, 20), slice(0, 10))
    fringe = block(slice(0, 20), slice(10, 11))  # 20 pixels, attached to the river
    out = run(prob(flood=fringe), ctx(permanent=river))
    assert (out[fringe] == 2).all()


@pytest.mark.parametrize(
    "day, expected",
    [(JULY, 3), (date(2025, 12, 20), 3), (date(2026, 8, 31), 3), (NOVEMBER, 2)],
)
def test_seasonal_paddy_water_outside_the_flood_season(day, expected):
    c = ctx(cropland=BIG, seasonal=BIG)
    assert (run(prob(flood=BIG), c, day=day)[BIG] == expected).all()


def test_seasonal_mask_is_the_one_of_the_pass_month():
    masks = np.zeros((9, *SHAPE), dtype=bool)
    masks[2] = BIG  # February
    c = Context(BIG & False, BIG, np.zeros(SHAPE, dtype="uint8"), masks)
    assert (run(prob(flood=BIG), c, day=date(2026, 2, 10))[BIG] == 3).all()
    assert (run(prob(flood=BIG), c, day=date(2026, 3, 10))[BIG] == 2).all()


def test_seasonal_needs_cropland_and_can_be_switched_off():
    assert (run(prob(flood=BIG), ctx(seasonal=BIG), day=JULY)[BIG] == 2).all()
    c = ctx(cropland=BIG, seasonal=BIG)
    assert (run(prob(flood=BIG), c, day=JULY, seasonal_rule=False)[BIG] == 2).all()


def test_nodata_stays_255_even_on_permanent_water():
    valid = ~block(slice(0, 5), slice(None))
    p = prob(flood=BIG)
    p[:, 30, 30] = np.nan
    out = run(p, ctx(permanent=BIG), valid=valid)
    assert (out[~valid] == 255).all() and out[30, 30] == 255


def test_predicted_permanent_class_is_kept():
    assert (run(prob(permanent=BIG))[BIG] == 1).all()


def test_config_values():
    assert load_config() == {
        "flood_threshold": 0.5,
        "max_slope_deg": 5,
        "min_area_ha": 0.5,
        "seasonal_from": "12-20",
        "seasonal_to": "08-31",
    }


def test_no_threshold_is_argmax():
    p = prob(flood=BIG)
    p[:, :10, :5] = np.array([0.3, 0.25, 0.45]).reshape(3, 1, 1)
    assert (run(p)[:10, :5] == 0).all()
    cfg = load_config()
    del cfg["flood_threshold"]
    assert (run(p, cfg=cfg)[BIG] == 2).all()


def test_maps_are_those_of_the_code_that_still_had_hysteresis():
    """SHA-256 of what postprocess gave with hysteresis off at commit a9ec9dc."""
    rng = np.random.default_rng(0)
    coarse = rng.integers(0, 100, (17, 10, 10)).repeat(4, 1).repeat(4, 2)
    p = (coarse[:3] + rng.integers(1, 40, (3, *SHAPE))).astype("float32")
    p /= p.sum(axis=0)
    c = Context(
        coarse[3] > 90, coarse[4] > 50, (coarse[5] // 14).astype("uint8"), coarse[6:15] > 70
    )
    cfg = load_config() | {"flood_threshold": 0.3}
    argmax = {k: v for k, v in cfg.items() if k != "flood_threshold"}
    maps = [
        run(p, c, day, coarse[15] > 10, cfg=x) for x in (cfg, argmax) for day in (JULY, NOVEMBER)
    ]
    assert set(np.unique(maps)) == {0, 1, 2, 3, 255}
    assert (
        hashlib.sha256(np.stack(maps).tobytes()).hexdigest()
        == "2757be85c743d99df8208a60a32a98e3818afb6861ceea82231fcc3900f04505"
    )
