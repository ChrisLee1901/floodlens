import json
from datetime import date
from types import SimpleNamespace
from typing import Any

import numpy as np
import probe_rice
import pytest
import tune_postprocess as tp
from numpy.lib.stride_tricks import sliding_window_view

from floodlens.context import Context
from floodlens.experiments import mean_ci
from floodlens.metrics import confusion
from floodlens.postprocess import load_config, postprocess

EVENTS = [f"E{i:02d}" for i in range(21)]
AT_1, AT_2 = tp.TEMPERATURES.index(1.0), tp.TEMPERATURES.index(2.0)


def conf(hit, false, missed):
    c = np.zeros((4, 4), "int64")
    c[2, 2], c[0, 2], c[2, 0] = hit, false, missed
    return c


def nll(lowest) -> dict[str, np.ndarray]:
    """Every activation has its lowest NLL at one temperature."""
    curve: np.ndarray = np.square(np.arange(len(tp.TEMPERATURES)) - lowest)
    return dict.fromkeys(EVENTS, curve)


def table(argmax, at, other=(10, 0, 90)):
    """{activation: counts}: the argmax, and one (hit, false, missed) per threshold in `at`."""
    rules = [conf(*argmax)] + [conf(*at.get(t, other)) for t in tp.THRESHOLDS]
    return dict.fromkeys(EVENTS, np.stack(rules))


def test_the_grids_are_those_of_the_adrs():
    assert tp.TEMPERATURES[0] == 0.5 and tp.TEMPERATURES[-1] == 3.0 and 1.0 in tp.TEMPERATURES
    assert np.diff(tp.TEMPERATURES) == pytest.approx(0.05)
    assert tp.THRESHOLDS == [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]


def test_fbeta_weighs_missed_flood_twice_as_much_as_false():
    assert tp.fbeta(conf(60, 20, 40)) == pytest.approx(3 * 60 / (3 * 60 + 2 * 40 + 20))
    precision, recall = 60 / 80, 60 / 100
    assert tp.fbeta(conf(60, 20, 40)) == pytest.approx(
        3 * precision * recall / (2 * precision + recall)
    )


def test_nll_is_of_the_calibrated_true_class_and_has_a_floor():
    # pixels: p(true) 0.8; no data; exactly 0, as float16 leaves it
    prob = np.array([[0.8, 0.1, 1.0], [0.1, 0.1, 0.0], [0.1, 0.8, 0.0]], "float32")[:, None]
    got = tp.nll_sums(prob, np.array([[0, 255, 2]], "uint8"))
    assert got[AT_1] == pytest.approx(-np.log(0.8) - np.log(1e-7), rel=1e-5)
    root = np.sqrt([0.8, 0.1, 0.1])
    assert got[AT_2] == pytest.approx(-np.log(root[0] / root.sum()) - np.log(1e-7), rel=1e-5)


def test_temperature_weighs_activations_alike():
    one, two = (nll(i)[EVENTS[0]] for i in (0, 20))
    assert tp.fit_temperature({"a": one, "b": two}, ["a", "b"]) == tp.TEMPERATURES[10]
    assert tp.fit_temperature({"a": one, "b": two}, ["b"]) == tp.TEMPERATURES[20]


def test_a_tied_threshold_is_the_one_nearest_a_half():
    good = (90, 0, 10)
    assert tp.fit_threshold(table(good, {0.3: good, 0.6: good}), EVENTS) == 0.6
    assert tp.fit_threshold(table(good, {0.4: good, 0.6: good}), EVENTS) == 0.4
    assert tp.fit_threshold(table(good, {0.3: (91, 0, 9), 0.5: good}), EVENTS) == 0.3


def test_a_better_threshold_passes_and_is_fitted_at_the_temperature():
    at = {
        1.0: table((60, 10, 40), {0.7: (90, 20, 10)}),
        2.0: table((60, 10, 40), {0.4: (90, 20, 10)}),
    }
    got = tp.threshold_rule(nll(AT_2), at.__getitem__)
    assert got["passed"] and got["threshold"] == 0.4 and got["spread"] == {"0.4": 21}
    assert got["held_out"]["fbeta_gain"] == pytest.approx(
        tp.fbeta(conf(90, 20, 10)) - tp.fbeta(conf(60, 10, 40))
    )
    assert {r["temperature"] for r in got["per_fold"]} == {2.0}


def test_the_held_out_activation_has_no_say_in_its_own_threshold():
    # alone, the first activation is so bad at 0.4 that it turns the mean to 0.5
    raw = table((60, 0, 40), {0.4: (62, 0, 38), 0.5: (61, 0, 39)})
    raw = raw | {EVENTS[0]: table((60, 0, 40), {0.4: (1, 0, 99), 0.5: (61, 0, 39)})[EVENTS[0]]}
    got = tp.threshold_rule(nll(AT_1), lambda _: raw)
    assert [r["threshold"] for r in got["per_fold"]] == [0.4] + [0.5] * 20
    assert got["per_fold"][0]["fbeta"] == pytest.approx(tp.fbeta(conf(1, 0, 99)))


def test_no_certain_fbeta_gain_keeps_the_argmax():
    # a few activations gain much, most lose a little: the mean rises, its lower bound does not
    raw = table((60, 0, 40), {0.4: (59, 0, 41)}, other=(1, 0, 99))
    raw |= dict.fromkeys(EVENTS[:2], table((60, 0, 40), {0.4: (90, 0, 10)})[EVENTS[0]])
    got = tp.threshold_rule(nll(AT_1), lambda _: raw)
    assert got["held_out"]["fbeta_gain"] > 0 > got["held_out"]["fbeta_ci90"][0]
    assert not got["passed"]
    diff = np.array([r["fbeta"] - r["fbeta_old"] for r in got["per_fold"]])
    assert got["held_out"]["fbeta_ci90"] == list(mean_ci(diff, level=0.90))


@pytest.mark.parametrize(("false", "passes"), [(70, True), (71, False)])
def test_a_threshold_may_cost_a_hundredth_of_val_macro(false, passes):
    # hit 80, missed 20 against an argmax of 60 / 100 + 0
    got = tp.threshold_rule(nll(AT_1), lambda _: table((48, 0, 52), {0.4: (80, false, 20)}))
    gains = got["held_out"]
    assert gains["fbeta_ci90"][0] > 0
    assert got["passed"] == (gains["val_macro_gain"] >= -0.01) == passes


def test_the_gate_is_a_point_over_the_argmax_of_the_same_model():
    assert tp.REFERENCE == 0.000890956839455198
    assert tp.dry_ok(tp.REFERENCE + 0.0099)
    assert not tp.dry_ok(tp.REFERENCE + 0.0101)


def flat(hit, false=0):
    return dict.fromkeys(EVENTS, conf(hit, false, 1000 - hit))


def test_folds_are_by_name_modulo_five_and_choose_without_their_own():
    # option 2 is far better in fold 0 only, option 1 a little better elsewhere
    first = EVENTS[::5]
    two = flat(500) | dict.fromkeys(first, conf(1000, 0, 0))
    got = tp.option_rule(flat(500), {1: flat(520), 2: two})
    folds = {r["activation"]: (r["fold"], r["option"]) for r in got["per_fold"]}
    assert list(map(folds.__getitem__, EVENTS[:6])) == [
        (0, 1), (1, 2), (2, 2), (3, 2), (4, 2), (0, 1),
    ]  # fmt: skip
    assert len(folds) == 21 and got["option"] == 2
    # the mean of the 21 values, not of the 5 folds
    assert got["held_out"]["val_macro_gain"] == pytest.approx(5 * 0.02 / 21)


@pytest.mark.parametrize(("hit", "passes"), [(505, True), (504, False)])
def test_a_rule_needs_half_a_hundredth_of_val_macro(hit, passes):
    assert tp.option_rule(flat(500), {1: flat(hit)})["passed"] == passes


def test_a_rule_may_not_lower_fbeta():
    # fewer false alarms for a little less flood: IoU up, F-beta down
    got = tp.option_rule(flat(600, 400), {1: flat(560, 250)})
    assert got["held_out"]["val_macro_gain"] >= 0.005 and got["held_out"]["fbeta_gain"] < 0
    assert not got["passed"]


# --- a whole run on stored files

SIZE, BASE = 128, {k: v for k, v in load_config().items() if k != "flood_threshold"}
BASE = BASE | {"overlap": 64, "tta": False}


def prob_map(sure, weak):
    """Flood 0.9 on `sure`, 0.42 on `weak` (not the argmax), 0.05 elsewhere."""
    flood = np.where(sure, 0.9, np.where(weak, 0.42, 0.05))
    water = np.full(flood.shape, 0.02)
    return np.stack([1 - flood - water, water, flood]).astype("float16")


@pytest.fixture
def stored(tmp_path, monkeypatch):
    """make(**layers) writes an infer_v2 output: three tiles in each of five activations."""
    events = EVENTS[:5]
    monkeypatch.setattr(tp, "COUNTED", 5)
    monkeypatch.setattr(tp, "REFERENCE", 0.0)

    def make(prob, label, dry_weak=False, valid: Any = None, slope: Any = 0):
        source = tmp_path / "source"
        for folder in ("prob", "aux", "dry"):
            (source / folder).mkdir(parents=True)
        names = [f"{e}-{i}" for e in events for i in range(3)]
        names += ["Z-0"]  # one tile: does not count
        full = np.ones_like(label) if valid is None else valid
        bands = np.stack([label, full, np.full_like(label, slope), label * 0, label * 0])
        tiles: dict[str, Any] = dict.fromkeys(names, prob)
        np.savez(source / "prob" / "val.npz", **tiles)
        tiles = dict.fromkeys(names, bands.astype("uint8"))
        np.savez(source / "aux" / "val.npz", **tiles)
        none, all_ = np.zeros((SIZE, SIZE), bool), np.ones((SIZE, SIZE), bool)
        for scene in probe_rice.passes():
            weak = none.copy()
            weak[:40, :40] = dry_weak
            layers = {"permanent": none, "cropland": all_, "slope": none.astype("uint8")}
            layers |= {"seasonal": np.zeros((9, SIZE, SIZE), bool), "valid": all_}
            np.savez(source / "dry" / scene.id, prob=prob_map(none, weak), **layers)
        counts = confusion(tp.classify(prob), label).tolist()
        made = {
            "run": "x",
            "chosen": "a",
            "int8": {"a": {"sha256": "b"}},
            "saved": {"aux_bands": tp.AUX_BANDS, "per_activation": dict.fromkeys(events, 0)},
            "dry_fp": {"all": {"int8": {"dry_fp_raw": 0.0}}, "postprocess": BASE},
        }
        (source / "infer_v2.json").write_text(json.dumps(made), "utf-8")
        per_tile = {"saved": dict.fromkeys(names, counts)}
        (source / "val_per_tile.json").write_text(json.dumps(per_tile), "utf-8")
        return source

    flood = np.zeros((SIZE, SIZE), bool)
    flood[:80, :80] = True
    sure = flood.copy()
    sure[:, 60:] = False
    return SimpleNamespace(
        make=make, flood=flood, sure=sure, weak=flood & ~sure, label=flood.astype("uint8") * 2
    )


def test_the_whole_run_takes_a_lower_threshold(stored, tmp_path):
    source = stored.make(prob_map(stored.sure, stored.weak), stored.label)
    got = tp.run(source, tmp_path / "out")
    assert got["threshold"]["on"] and got["threshold"]["dry_fp_raw"] == 0
    assert got["final"]["val_macro"] == 1 and got["final"]["fbeta"] == 1
    # nothing is left to gain, so every other rule stays as it was
    assert not any(got[k]["on"] for k in tp.RULES)
    extra = {"temperature": got["temperature"]["value"]}
    extra["flood_threshold"] = got["threshold"]["threshold"]
    assert got["postprocess"] == BASE | extra and extra["flood_threshold"] < 0.5
    assert json.loads((tmp_path / "out/tune.json").read_text("utf-8")) == json.loads(
        json.dumps(got)
    )
    assert not (tmp_path / "out" / tp.STATE).exists()


def test_false_alarms_in_the_dry_season_bring_back_the_argmax(stored, tmp_path):
    source = stored.make(prob_map(stored.sure, stored.weak), stored.label, dry_weak=True)
    got = tp.run(source, tmp_path / "out")
    assert got["threshold"]["passed"] and not got["threshold"]["on"]
    assert got["threshold"]["dry_fp_raw"] == pytest.approx(1600 / SIZE**2)
    assert "flood_threshold" not in got["postprocess"] and "hysteresis" not in got["postprocess"]
    assert got["hysteresis"] == {"on": False, "skipped": "argmax"}
    assert got["final"]["val_macro"] == pytest.approx(0.75)  # 60 of 80 columns
    assert got["final"]["dry_fp_raw"] == 0


def flood_map(flood, slope=None, **rules):
    """Where postprocess says flood, after `hysteresis`, for the probabilities `flood`."""
    none = np.zeros(flood.shape, bool)
    slope = none.astype("uint8") if slope is None else slope
    ctx = Context(none, none, slope, np.zeros((9, *flood.shape), bool))
    prob = np.stack([1 - flood, 0 * flood, flood]).astype("float32")
    cfg = load_config() | {"min_area_ha": 0.01} | rules
    prob = tp.hysteresis(prob, ctx, ~none, cfg)
    return postprocess(prob, ctx, date(2026, 11, 1), ~none, cfg) == 2


def test_hysteresis_spreads_from_every_seed_and_only_from_seeds():
    p = np.random.default_rng(0).choice([0.1, 0.35, 0.45, 0.6], size=(40, 40))
    seeds = p >= 0.5
    assert np.array_equal(flood_map(p), seeds)
    assert np.array_equal(flood_map(p, flood_threshold=None, hysteresis=0.2), seeds)  # argmax
    for d in (0.1, 0.2):
        want = seeds
        while True:  # one pixel further in all 8 directions, until nothing changes
            near = sliding_window_view(np.pad(want, 1), (3, 3)).any(axis=(-1, -2))
            if np.array_equal(wider := near & (p >= 0.5 - d), want):
                break
            want = wider
        got = flood_map(p, hysteresis=d)
        assert np.array_equal(got, want) and got[seeds].all()


def test_hysteresis_follows_a_winding_river_but_not_a_patch_of_its_own():
    weak = np.zeros((40, 40), bool)
    weak[:, :30] = True
    for i, row in enumerate(range(3, 39, 4)):  # walls with a gap at alternating ends
        weak[row, slice(0, 29) if i % 2 else slice(1, 30)] = False
    river = weak.copy()
    weak[:, 35:] = True
    p = np.where(weak, 0.45, 0)
    p[0, 0] = 0.9
    assert np.array_equal(flood_map(p, hysteresis=0.1), river)


def test_hysteresis_does_not_cross_a_steep_strip():
    p = np.zeros((40, 40))
    p[:10, :30] = 0.4
    p[:10, :10] = 0.9
    slope = np.zeros(p.shape, "uint8")
    slope[:, 15] = 9
    got = flood_map(p, slope, hysteresis=0.2)
    assert got[:10, :15].all() and not got[:, 15:].any()


def test_a_perfect_argmax_is_kept(stored, tmp_path):
    source = stored.make(prob_map(stored.flood, stored.weak & False), stored.label)
    got = tp.run(source, tmp_path / "out")
    assert not got["threshold"]["passed"] and "dry_fp_raw" not in got["threshold"]
    assert got["postprocess"] == BASE | {"temperature": got["temperature"]["value"]}


def test_the_slope_filter_goes_when_it_costs_flood_and_90_is_off(stored, tmp_path):
    steep = np.where(stored.weak, 30, 0).astype("uint8")
    source = stored.make(prob_map(stored.flood, stored.weak & False), stored.label, slope=steep)
    got = tp.run(source, tmp_path / "out")
    assert got["max_slope_deg"]["on"] and got["max_slope_deg"]["now"] == 5
    assert got["postprocess"]["max_slope_deg"] == 90 and got["final"]["val_macro"] == 1


def test_a_rule_that_fails_the_gate_stays_off(stored, tmp_path, monkeypatch):
    steep = np.where(stored.weak, 30, 0).astype("uint8")
    source = stored.make(prob_map(stored.flood, stored.weak & False), stored.label, slope=steep)
    real = probe_rice.count

    def count(prob, ctx, day, valid, cfg=None):
        assert cfg
        return real(prob, ctx, day, valid, cfg) | (
            {"raw": 9999} if cfg["max_slope_deg"] > 5 else {}
        )

    monkeypatch.setattr(probe_rice, "count", count)
    got = tp.run(source, tmp_path / "out")
    assert got["max_slope_deg"]["passed"] and not got["max_slope_deg"]["on"]
    assert got["postprocess"]["max_slope_deg"] == 5


def test_pixels_without_imagery_and_unknown_slope_do_not_count(stored, tmp_path):
    # the missed flood has no imagery, so nothing is missed; a slope of 255 is not "steep"
    valid = (~stored.weak).astype("uint8")
    prob = prob_map(stored.sure, stored.weak & False)
    got = tp.run(stored.make(prob, stored.label, valid=valid, slope=255), tmp_path / "out")
    assert got["final"]["val_macro"] == 1
    assert got["postprocess"] == BASE | {"temperature": got["temperature"]["value"]}


def test_a_cut_off_run_goes_on_and_ends_the_same(stored, tmp_path):
    source = stored.make(prob_map(stored.sure, stored.weak), stored.label)
    whole = tp.run(source, tmp_path / "whole")
    calls = []

    def stop_at(n):
        def in_time():
            calls.append(1)
            if len(calls) == n:
                raise TimeoutError

        return in_time

    for n in (5, 30):
        calls.clear()
        with pytest.raises(TimeoutError):
            tp.run(source, tmp_path / "out", stop_at(n))
    calls.clear()
    assert tp.run(source, tmp_path / "out", stop_at(None)) == whole
    total = len(calls)
    calls.clear()
    tp.run(source, tmp_path / "again", stop_at(None))
    assert len(calls) == total + 4 + 29  # nothing was counted twice


def test_probabilities_that_are_not_the_scored_ones_stop_the_run(stored, tmp_path, monkeypatch):
    source = stored.make(prob_map(stored.sure, stored.weak), stored.label)
    path = source / "val_per_tile.json"
    right = path.read_text("utf-8")
    counts = json.loads(right)
    counts["saved"][f"{EVENTS[0]}-0"][0][0] += 1
    path.write_text(json.dumps(counts), "utf-8")
    with pytest.raises(RuntimeError, match="not as infer_v2 counted"):
        tp.run(source, tmp_path / "out")
    path.write_text(right, "utf-8")
    monkeypatch.setattr(tp, "REFERENCE", 0.1)
    with pytest.raises(RuntimeError, match="another infer_v2 output"):
        tp.run(source, tmp_path / "out")


def test_a_run_on_noisy_tiles_agrees_with_the_rules_written_out_again(stored, tmp_path):
    """Other arithmetic than the script's, on overconfident probabilities that differ by tile."""
    source = stored.make(prob_map(stored.sure, stored.weak), stored.label)
    rng = np.random.default_rng(0)
    names = [f"{e}-{i}" for e in EVENTS[:5] for i in range(3)]
    probs, labels, counts = {}, {}, {}
    for k, name in enumerate(names):
        labels[name] = np.roll(stored.label, k, axis=1)
        logits = rng.normal(0, 1, (3, SIZE, SIZE))
        logits[0] += 1.5
        logits[2] += (labels[name] == 2) * (1.0 + 0.2 * (k // 3))
        p = np.exp(1.8 * logits)  # too sure of itself: the temperature has to go over 1
        probs[name] = (p / p.sum(axis=0)).astype("float16")
        counts[name] = confusion(tp.classify(probs[name]), labels[name]).tolist()
    bands: dict[str, Any] = {
        n: np.stack([x, x * 0 + 1, x * 0, x * 0, x * 0]) for n, x in labels.items()
    }
    np.savez(source / "prob" / "val.npz", **probs)
    np.savez(source / "aux" / "val.npz", **bands)
    (source / "val_per_tile.json").write_text(json.dumps({"saved": counts}), "utf-8")
    layers: dict[str, Any] = dict(np.load(source / "dry" / f"{probe_rice.passes()[0].id}.npz"))
    for i, scene in enumerate(probe_rice.passes()):
        layers["prob"] = prob_map(stored.sure & False, stored.sure & False)
        layers["prob"][:, :12, : 10 + i] = np.array([0.73, 0.02, 0.25])[:, None, None]
        np.savez(source / "dry" / scene.id, **layers)

    def soft(p, temperature):
        logs = np.log(np.maximum(p.astype("float64"), 1e-30)) / temperature
        return np.exp(logs) / np.exp(logs).sum(axis=0)

    def nll_of(event, temperature):
        own = [n for n in names if n.startswith(event)]
        each = [-np.log(np.choose(labels[n], soft(probs[n], temperature)).clip(1e-7)) for n in own]
        return np.mean(each)

    def scores(event, flood_of):
        own = [n for n in names if n.startswith(event)]
        flood = np.stack([flood_of(n) for n in own])
        truth = np.stack([labels[n] == 2 for n in own])
        hit = (flood & truth).sum()
        return 3 * hit / (2 * truth.sum() + flood.sum()), hit / (flood | truth).sum()

    def over(temperature, threshold):
        return lambda n: soft(probs[n], temperature)[2] >= threshold

    def fit(events):
        means = {t: np.mean([nll_of(e, t) for e in events]) for t in tp.TEMPERATURES}
        t = min(means, key=means.__getitem__)
        by = {x: np.mean([scores(e, over(t, x))[0] for e in events]) for x in tp.THRESHOLDS}
        return t, max(by, key=by.__getitem__)

    got = tp.run(source, tmp_path / "out")
    for row in got["threshold"]["per_fold"]:
        rest = [e for e in EVENTS[:5] if e != row["activation"]]
        assert (row["temperature"], row["threshold"]) == fit(rest)
        new = scores(row["activation"], over(row["temperature"], row["threshold"]))
        old = scores(row["activation"], lambda n: probs[n].argmax(axis=0) == 2)
        assert (row["fbeta"], row["iou"]) == pytest.approx(new, rel=1e-3)
        assert (row["fbeta_old"], row["iou_old"]) == pytest.approx(old, rel=1e-9)
    temperature, threshold = fit(EVENTS[:5])
    assert temperature > 1
    assert (got["temperature"]["value"], got["threshold"]["threshold"]) == (temperature, threshold)
    # 0.25 is over the threshold only once it is calibrated
    assert 0.25 < threshold <= soft(np.array([0.73, 0.02, 0.25]), temperature)[2]
    pixels = sum(12 * (10 + i) for i in range(8))
    assert got["threshold"]["dry_fp_raw"] == pytest.approx(pixels / (8 * SIZE**2))
    none = np.zeros((SIZE, SIZE), bool)
    ctx = Context(none, none, none.astype("uint8"), np.zeros((9, SIZE, SIZE), bool))
    maps = {
        n: postprocess(
            soft(probs[n], temperature), ctx, date(2026, 11, 1), ~none, got["postprocess"]
        )
        for n in names
    }
    each = [scores(e, lambda n: maps[n] == 2)[::-1] for e in EVENTS[:5]]
    final = [got["final"][k] for k in ("val_macro", "fbeta")]
    assert final == pytest.approx(np.mean(each, axis=0), rel=1e-3)
