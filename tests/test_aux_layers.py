from datetime import UTC, date, datetime, timedelta

import numpy as np
import pytest

from floodlens import aux_layers, context, sentinel
from floodlens.preprocess import DB_RANGE, dequantize, quantize
from floodlens.types import Area, Scene

AREA = Area("t", "t", "t", (106.0, 16.0, 106.01, 16.01), 32648)
BEFORE = date(2024, 9, 1)
AFTER = date(2024, 9, 10)


def scene(day, orbit=55):
    when = datetime(day.year, day.month, day.day, 11, tzinfo=UTC)
    return Scene(f"t_{day:%Y%m%d}_{orbit}", "t", when, "s1a", orbit, (f"i{day:%Y%m%d}_{orbit}",))


def ago(days, start=BEFORE):
    return start - timedelta(days=days)


class Catalogue:
    """Whatever the date range, it returns every pass: the filter must be ours."""

    def __init__(self, monkeypatch, scenes, image=lambda s: 0.1):
        self.scenes, self.image, self.searches, self.read = scenes, image, [], []
        monkeypatch.setattr(sentinel, "find_scenes", lambda *a: list(self.scenes))
        monkeypatch.setattr(sentinel, "_hrefs", self.hrefs)
        monkeypatch.setattr(sentinel, "read_scene", self.read_scene)
        aux_layers.reference_passes.cache_clear()

    def hrefs(self, ids):
        self.searches.append(ids)
        return [{"vv": i, "vh": i} for i in ids]

    def read_scene(self, s, area, hrefs=None):
        assert hrefs is None or [h["vv"] for h in hrefs] == list(s.items)
        self.read.append(s.id)
        return np.full((2, 3, 3), self.image(s), "float32")


def days(passes):
    return [(BEFORE - s.acquired.date()).days for s in passes]


def test_no_pass_after_before_closer_than_12_days_older_than_365_or_of_another_orbit(monkeypatch):
    kept = [scene(ago(d)) for d in (365, 100, 12)]
    others = [scene(ago(d)) for d in (366, 11, 0, -5)] + [scene(ago(50), orbit=18)]
    Catalogue(monkeypatch, sorted(kept + others, key=lambda s: s.acquired))
    assert days(aux_layers.reference_passes(AREA, 55, BEFORE, 365)) == [365, 100, 12]


@pytest.mark.parametrize("n", [5, 59])
def test_passes_are_spread_with_the_newest_and_the_oldest_and_searched_once(monkeypatch, n):
    every = [scene(ago(12 + 5 * k)) for k in reversed(range(n))]
    fake = Catalogue(monkeypatch, every)
    aux_layers.reference_stats(AREA, 55, BEFORE)
    used = aux_layers.reference_passes(AREA, 55, BEFORE, 365)
    assert len(used) == min(n, aux_layers.N_PASSES)
    assert used[0] == every[0] and used[-1] == every[-1]
    assert len(fake.searches) == 1 and len(fake.searches[0]) == len(used)
    assert sorted(fake.read) == [s.id for s in used]


def test_three_passes_give_none_and_four_give_median_and_sd_in_db(monkeypatch):
    four = [scene(ago(d)) for d in (80, 60, 40, 20)]
    Catalogue(monkeypatch, four[1:])
    assert aux_layers.reference_stats(AREA, 55, BEFORE) is None
    levels = dict(zip([s.id for s in four], (-20, -18, -12, -10), strict=True))
    Catalogue(monkeypatch, four, lambda s: 10 ** (levels[s.id] / 10))
    out = aux_layers.reference_stats(AREA, 55, BEFORE)
    assert out is not None and out.shape == (4, 3, 3)
    assert out[:2] == pytest.approx(-15, abs=1e-4)
    assert out[2:] == pytest.approx(np.std([-20, -18, -12, -10]), abs=1e-4)


def test_a_pixel_seen_three_times_is_missing_and_constant_passes_hit_the_sd_floor(monkeypatch):
    four = [scene(ago(d)) for d in (80, 60, 40, 20)]
    Catalogue(monkeypatch, four)

    def read(s, area, hrefs=None):
        out = np.full((2, 3, 3), 0.1, "float32")
        if s == four[0]:
            out[:, 0, 0] = np.nan
        return out

    monkeypatch.setattr(sentinel, "read_scene", read)
    out = aux_layers.reference_stats(AREA, 55, BEFORE)
    assert out is not None and np.isnan(out[:, 0, 0]).all() and np.isfinite(out[:, 1, 1]).all()
    codes = aux_layers.load_aux(["stats"], AREA, scene(AFTER))["stats"]
    assert codes.dtype == np.uint8 and codes[:, 0, 0].tolist() == [0, 0, 0, 0]
    assert codes[:2, 1, 1].tolist() == quantize(np.array([0.1, 0.1])).tolist()
    assert codes[2:, 1, 1].tolist() == [1, 1]  # 1 = 0.5 dB


def test_load_aux_never_returns_zeros_for_a_missing_layer(monkeypatch):
    Catalogue(monkeypatch, [scene(ago(20))])
    with pytest.raises(context.MissingAux, match="aux_missing"):
        aux_layers.load_aux(["stats"], AREA, scene(AFTER))
    with pytest.raises(ValueError, match="unknown"):
        aux_layers.load_aux(["cover"], AREA, scene(AFTER))


def test_encode_errs_by_at_most_one_step_and_keeps_0_for_missing():
    lo, hi = aux_layers.SD_RANGE
    x = np.linspace(lo, hi, 1000)
    codes = aux_layers.encode(x, lo, hi)
    assert codes.dtype == np.uint8 and codes.min() == 1 and codes.max() == 255
    step = (hi - lo) / 254
    assert np.abs(lo + (codes - 1.0) * step - x).max() <= step
    assert aux_layers.encode(np.array([np.nan, lo - 9, hi + 9]), lo, hi).tolist() == [0, 1, 255]
    # the medians are coded as the tiles are
    db = np.linspace(-40, 10, 500)
    np.testing.assert_array_equal(aux_layers.encode(db, *DB_RANGE), quantize(10 ** (db / 10)))


def test_single_passes_are_the_latest_near_and_far_one_without_the_skipped_day(monkeypatch):
    # gaps counted from the "after" pass, 9 days after BEFORE
    gaps = [(200, 1), (61, 2), (60, 3), (30, 4), (25, 5)]
    passes = [scene(ago(g, AFTER)) for g, _ in gaps]
    levels = {s.id: -g / 10 for s, (g, _) in zip(passes, gaps, strict=True)}
    Catalogue(monkeypatch, passes, lambda s: 10 ** (levels[s.id] / 10))
    out = aux_layers.single_passes(AREA, scene(AFTER), skip=ago(25, AFTER))
    db = 10 * np.log10(dequantize(out[:, 0, 0]))
    assert db == pytest.approx([-3, -3, -6.1, -6.1], abs=0.1)
    out = aux_layers.single_passes(AREA, scene(AFTER), skip=None)
    assert 10 * np.log10(dequantize(out[0, 0, 0])) == pytest.approx(-2.5, abs=0.1)


def test_no_single_pass_gives_zeros(monkeypatch):
    Catalogue(monkeypatch, [])
    out = aux_layers.single_passes(AREA, scene(AFTER), skip=None)
    assert out.shape == (4, *sentinel.grid(AREA)[1]) and out.dtype == np.uint8 and not out.any()


def test_month_start_is_the_first_day_of_the_month_of_the_pass():
    assert aux_layers.month_start(scene(AFTER)) == BEFORE
