"""Temperature, flood threshold and post-processing of a model (Task 2B.6, ADR 0016 and 0017).

    uv run python scripts/tune_postprocess.py --source <output of infer_v2> --out runs/tune

Works on the probabilities stored by kaggle/src/infer_v2.py, `val` and `dry_eval` only. Every rule
is applied here, in the order of the ADRs, and nothing is tried twice. tune.json holds the numbers
the rules used and the final `postprocess` for models/production.json. The counts of a run that was
cut off are in tune_state.part; the next run with the same code and input goes on from them.
"""

import argparse
import hashlib
import json
import time
from collections.abc import Callable, Iterable
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import probe_rice

from floodlens.context import SEASON_MONTHS, Context
from floodlens.experiments import EPS, mean_ci, verdict
from floodlens.infer import calibrate, classify
from floodlens.metrics import FLOOD, confusion, counted_events, flood_iou
from floodlens.postprocess import postprocess
from floodlens.types import CLASSES

TEMPERATURES = [round(0.5 + 0.05 * i, 2) for i in range(51)]  # 0.5-3.0
THRESHOLDS = [round(0.3 + 0.05 * i, 2) for i in range(9)]  # 0.30-0.70
BETA2 = 2
MIN_PROB = 1e-7  # below this float16 stores 0
MAX_DROP = 0.01  # val_macro a new threshold may cost
FOLDS, GAIN = 5, 0.005  # val_macro a post-processing rule must add
# the values that may replace the current one, in this order; the first wins a tie
RULES: dict[str, tuple[float, ...]] = {
    "hysteresis": (0.1, 0.2),  # now: none
    "min_area_ha": (0.2, 1.0),  # now: 0.5
    "max_slope_deg": (90,),  # now: 5. No slope is over 90 degrees: the filter is off
}
COUNTED = 21  # activations of `val` that val_macro counts
REFERENCE = 0.000890956839455198  # dry_fp_raw of the INT8 argmax, experiments/infer_v2-i1_full.json
DRY_TOLERANCE = 2e-5  # the reference was counted before the probabilities became float16
AUX_BANDS = ["label", "valid", "slope", "permanent", "cropland"]
UNKNOWN, IGNORE = 255, CLASSES["nodata"]
CODE = [f"src/floodlens/{m}.py" for m in ("infer", "postprocess", "metrics", "experiments")]
CODE += ["scripts/tune_postprocess.py", "scripts/probe_rice.py", "data/dry_passes.csv"]
STATE = "tune_state.part"  # not a .json: scripts/kaggle_run.py leaves it on Kaggle

Table = dict[str, np.ndarray]  # {activation: counts}


# --- the rules


def fbeta(c: np.ndarray) -> float:
    """F-beta of the flood class from a 4x4 confusion matrix."""
    hit = c[FLOOD, FLOOD]
    false, missed = c[:, FLOOD].sum() - hit, c[FLOOD].sum() - hit
    return float((1 + BETA2) * hit / ((1 + BETA2) * hit + BETA2 * missed + false))


def _iou(c: np.ndarray) -> float:
    if (iou := flood_iou(c)) is None:
        raise ValueError("an activation without flood cannot be scored")
    return iou


def nll_sums(prob: np.ndarray, label: np.ndarray) -> list[float]:
    """Summed negative log-likelihood of the labelled pixels at each of TEMPERATURES."""
    keep = label != IGNORE
    prob, truth = prob[:, keep], label[keep][None].astype("int64")
    out = []
    for temperature in TEMPERATURES:
        p = np.take_along_axis(calibrate(prob, temperature), truth, axis=0)
        out.append(float(-np.log(np.maximum(p, MIN_PROB)).sum(dtype="float64")))
    return out


def fit_temperature(nll: Table, events: Iterable[str]) -> float:
    """The temperature with the lowest mean over `events` of their mean NLL per pixel."""
    return TEMPERATURES[int(np.mean([nll[e] for e in events], axis=0).argmin())]


def fit_threshold(raw: Table, events: Iterable[str]) -> float:
    """The best mean F-beta; a tie goes to the threshold nearest 0.5, then to the lower one."""
    scores = np.mean([[fbeta(c) for c in raw[e][1:]] for e in events], axis=0)
    tied = [t for t, s in zip(THRESHOLDS, scores, strict=True) if s >= scores.max() - EPS]
    return min(tied, key=lambda t: (round(abs(t - 0.5), 2), t))


def dry_ok(new: float) -> bool:
    """The dry part of rule 4, against the argmax of the same model."""
    return verdict(1.0, (1.0, 1.0), new, REFERENCE) == "keep"


def _gains(rows: list[dict]) -> dict[str, float]:
    means = {k: float(np.mean([r[k] for r in rows])) for k in ("iou", "iou_old", "fbeta")}
    means["fbeta_old"] = float(np.mean([r["fbeta_old"] for r in rows]))
    return means | {
        "val_macro_gain": means["iou"] - means["iou_old"],
        "fbeta_gain": means["fbeta"] - means["fbeta_old"],
    }


def _row(activation: str, new: np.ndarray, old: np.ndarray) -> dict:
    row: dict[str, Any] = {"activation": activation, "iou": _iou(new)}
    return row | {"iou_old": _iou(old), "fbeta": fbeta(new), "fbeta_old": fbeta(old)}


def threshold_rule(nll: Table, raw: Callable[[float], Table]) -> dict:
    """ADR 0016, 3-5: each activation is scored with the temperature and threshold of the others.

    raw(temperature) is {activation: (1 + thresholds, 4, 4)}, the argmax first.
    """
    rows = []
    for held in sorted(nll):
        rest = [e for e in sorted(nll) if e != held]
        temperature = fit_temperature(nll, rest)
        table = raw(temperature)
        threshold = fit_threshold(table, rest)
        new = table[held][1 + THRESHOLDS.index(threshold)]
        row = _row(held, new, table[held][0])
        rows.append(row | {"temperature": temperature, "threshold": threshold})
    gains = _gains(rows)
    ci = mean_ci(np.array([r["fbeta"] - r["fbeta_old"] for r in rows]))
    passed = gains["fbeta_gain"] > EPS and ci[0] > EPS
    passed = passed and gains["val_macro_gain"] >= -MAX_DROP - EPS
    picked = [r["threshold"] for r in rows]
    return {
        "held_out": gains | {"fbeta_ci90": list(ci)},
        "passed": bool(passed),
        "threshold": fit_threshold(raw(fit_temperature(nll, sorted(nll))), sorted(nll)),
        "spread": {str(t): picked.count(t) for t in THRESHOLDS if t in picked},
        "per_fold": rows,
    }


def option_rule(old: Table, options: dict[float, Table]) -> dict:
    """ADR 0017: in each of 5 folds the option with the best val_macro on the other 4 is scored."""
    events = sorted(old)

    def best(among: list[str]) -> float:
        return max(options, key=lambda o: round(np.mean([_iou(options[o][e]) for e in among]), 9))

    rows = []
    for k in range(FOLDS):
        option = best([e for i, e in enumerate(events) if i % FOLDS != k])
        for e in events[k::FOLDS]:
            rows.append(_row(e, options[option][e], old[e]) | {"fold": k, "option": option})
    gains = _gains(rows)
    passed = gains["val_macro_gain"] >= GAIN - EPS and gains["fbeta_gain"] >= -EPS
    return {"held_out": gains, "passed": passed, "option": best(events), "per_fold": rows}


# --- hysteresis: tried, dropped (docs/experiments.md) and so not in floodlens.postprocess


def _spread(seed: np.ndarray, low: np.ndarray) -> np.ndarray:
    """The pixels of `low` joined to a seed through `low`, diagonals included."""
    out, found = seed & low, -1
    # row by row in the four directions, until a round finds nothing new
    while found != (found := int(out.sum())):
        for reached, allowed in ((out, low), (out.T, low.T)):
            for step in (1, -1):
                a, b = reached[::step], allowed[::step]
                for i in range(1, len(a)):
                    near = a[i - 1].copy()
                    near[1:] |= a[i - 1, :-1]
                    near[:-1] |= a[i - 1, 1:]
                    a[i] |= near & b[i]
    return out


def hysteresis(prob: np.ndarray, ctx: Context, valid: np.ndarray, cfg: dict) -> np.ndarray:
    """`prob` with flood spread from the pixels over the threshold to joined ones over
    threshold - cfg["hysteresis"], by lifting these to the threshold for `postprocess`."""
    d, threshold = cfg.get("hysteresis"), cfg.get("flood_threshold")
    if not d or threshold is None:
        return prob
    able = valid & np.isfinite(prob).all(axis=0) & (ctx.slope <= cfg["max_slope_deg"])
    flood = _spread(able & (prob[2] >= threshold), able & (prob[2] >= threshold - d))
    return np.stack([*prob[:2], np.where(flood, np.maximum(prob[2], threshold), prob[2])])


# --- the run


def _write(path: Path, body: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(body, indent=1) + "\n", "utf-8", newline="\n")
    tmp.replace(path)


def _whole(prob: np.ndarray) -> np.ndarray:
    """float16 rounding leaves sums a little off 1, which `calibrate` keeps at temperature 1."""
    prob = prob.astype("float32")
    return prob / prob.sum(axis=0)


def _event(tile: str) -> str:
    return tile.split("-")[0]


def run(source: Path, work: Path, in_time: Callable[[], None] = lambda: None) -> dict:
    """`in_time` is called before every tile and raises when there is no time for it."""
    work.mkdir(parents=True, exist_ok=True)
    made = json.loads((source / "infer_v2.json").read_text("utf-8"))
    saved = json.loads((source / "val_per_tile.json").read_text("utf-8"))["saved"]
    got = made["dry_fp"]["all"]["int8"]["dry_fp_raw"]
    if got != REFERENCE or made["saved"]["aux_bands"] != AUX_BANDS:
        raise RuntimeError(f"another infer_v2 output: {got}, {made['saved']['aux_bands']}")

    files = [*map(Path, CODE), source / "infer_v2.json", source / "val_per_tile.json"]
    same = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    state_path, state = work / STATE, {}
    if state_path.exists():
        state = json.loads(state_path.read_text("utf-8"))
    if state.get("same") != same:
        state = {"same": same}

    def over(step: str, names: list[str], one: Callable[[str], Any]) -> dict[str, Any]:
        """{name: one(name)}, going on where it stopped."""
        done = state.setdefault(step, {})
        todo, began = [n for n in names if n not in done], time.monotonic()
        try:
            for i, name in enumerate(todo, 1):
                in_time()
                done[name] = one(name)
                if i == 1 or i % 50 == 0 or i == len(todo):
                    _write(state_path, state)
                    took = time.monotonic() - began
                    left = took / i * (len(todo) - i)
                    print(f"{step}: {i}/{len(todo)}, {took:.0f} s, {left:.0f} s left", flush=True)
        finally:
            _write(state_path, state)
        return done

    # the activations that count are those of the labels as they are
    stacks: dict[str, list] = {}
    for name, c in saved.items():
        stacks.setdefault(_event(name), []).append(c)
    events = counted_events({e: np.array(c) for e, c in stacks.items()})
    if len(events) != COUNTED or events != sorted(made["saved"]["per_activation"]):
        raise RuntimeError(f"{len(events)} activations count, expected {COUNTED}: {events}")
    tiles = sorted(n for n in saved if _event(n) in events)
    scenes = {s.id: s for s in probe_rice.passes()}
    stored = {p.stem for p in (source / "dry").iterdir()}
    if stored != scenes.keys():
        raise RuntimeError(f"stored dry passes {stored}, expected {list(scenes)}")

    def by_event(done: dict[str, Any]) -> Table:
        return {
            e: np.sum([np.array(c) for n, c in done.items() if _event(n) == e], axis=0)
            for e in events
        }

    def dry(cfg: dict) -> dict:
        """dry_fp of a complete postprocess config, pooled over the 8 passes."""

        def one(scene: str) -> dict[str, int]:
            with np.load(source / "dry" / f"{scene}.npz") as f:
                layers = ("permanent", "cropland", "slope", "seasonal")
                ctx, valid = Context(**{k: f[k] for k in layers}), f["valid"]
                prob = calibrate(_whole(f["prob"]), cfg.get("temperature", 1))
            prob = hysteresis(prob, ctx, valid, cfg)
            return probe_rice.count(prob, ctx, scenes[scene].acquired.date(), valid, cfg)

        return probe_rice.pooled(list(over(f"dry {json.dumps(cfg)}", list(scenes), one).values()))

    with np.load(source / "prob" / "val.npz") as probs, np.load(source / "aux" / "val.npz") as aux:
        if not set(probs.files) == set(aux.files) == saved.keys():
            raise RuntimeError("the stored tiles are not those that infer_v2 scored")

        def read(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, Context]:
            """(probabilities, label, valid, context); what the map marks 255 has no label."""
            label, valid, slope, permanent, cropland = aux[name]
            valid = valid == 1
            context = Context(
                permanent=permanent == 1,
                cropland=cropland == 1,
                slope=np.where(slope == UNKNOWN, 0, slope),  # unknown is not steep
                seasonal=np.broadcast_to(False, (len(SEASON_MONTHS), *label.shape)),
            )
            return _whole(probs[name]), np.where(valid, label, IGNORE), valid, context

        def nll_of(name: str) -> list[float]:
            if confusion(classify(probs[name]), aux[name][0]).tolist() != saved[name]:
                raise RuntimeError(f"control failed: {name} is not as infer_v2 counted it")
            prob, label, _, _ = read(name)
            return [*nll_sums(prob, label), int((label != IGNORE).sum())]

        def raw(temperature: float) -> Table:
            def one(name: str) -> list:
                prob, label, _, _ = read(name)
                prob = calibrate(prob, temperature)
                rules = (None, *THRESHOLDS)
                return [confusion(classify(prob, t), label).tolist() for t in rules]

            return by_event(over(f"raw {temperature}", tiles, one))

        def maps(cfg: dict) -> Table:
            """The final maps; on `val` without the season rule, so the day does not matter."""

            def one(name: str) -> list:
                prob, label, valid, context = read(name)
                prob = hysteresis(calibrate(prob, cfg["temperature"]), context, valid, cfg)
                day = date(2000, 1, 1)
                out = postprocess(prob, context, day, valid, cfg, seasonal_rule=False)
                return confusion(out, label).tolist()

            return by_event(over(f"map {json.dumps(cfg)}", tiles, one))

        result: dict[str, Any] = {
            "run": made["run"],
            "model_sha256": made["int8"][made["chosen"]]["sha256"],
            "same": same,
            "tiles": len(tiles),
            "activations": events,
            "dry_fp_raw_reference": REFERENCE,
        }

        def save(**more: Any) -> None:
            result.update(more)
            _write(work / "tune.json", result)
            for key, value in more.items():
                print(key, json.dumps({k: v for k, v in value.items() if k != "per_fold"}))

        cfg = dict(made["dry_fp"]["postprocess"])
        if {"flood_threshold", "temperature", "hysteresis"} & cfg.keys():
            raise RuntimeError(f"the reference is not a plain argmax: {cfg}")
        again = dry(cfg)
        if abs(again["dry_fp_raw"] - REFERENCE) > DRY_TOLERANCE:
            raise RuntimeError(f"control failed: dry_fp_raw {again}, published {REFERENCE}")
        save(dry_control=again)

        # 1. temperature
        sums = by_event(over("nll", tiles, nll_of))
        nll = {e: s[:-1] / s[-1] for e, s in sums.items()}
        cfg["temperature"] = fit_temperature(nll, events)
        found, one = (
            float(np.mean([nll[e][TEMPERATURES.index(t)] for e in events]))
            for t in (cfg["temperature"], 1.0)
        )
        save(temperature={"value": cfg["temperature"], "nll": found, "nll_at_1": one})

        # 2. threshold; whatever fails, the argmax stays and no other threshold is tried
        rule = threshold_rule(nll, raw)
        rule["on"] = False
        if rule["passed"]:
            rule["dry_fp_raw"] = dry(cfg | {"flood_threshold": rule["threshold"]})["dry_fp_raw"]
            rule["on"] = dry_ok(rule["dry_fp_raw"])
        if rule["on"]:
            cfg["flood_threshold"] = rule["threshold"]
        save(threshold=rule)

        # 3. post-processing, each rule on top of those already taken
        for key, values in RULES.items():
            if key == "hysteresis" and "flood_threshold" not in cfg:
                save(hysteresis={"on": False, "skipped": "argmax"})
                continue
            rule = option_rule(maps(cfg), {v: maps(cfg | {key: v}) for v in values})
            rule |= {"on": False, "now": cfg.get(key)}
            if rule["passed"]:
                rule["dry_fp_raw"] = dry(cfg | {key: rule["option"]})["dry_fp_raw"]
                rule["on"] = dry_ok(rule["dry_fp_raw"])
            if rule["on"]:
                cfg[key] = rule["option"]
            save(**{key: rule})

        final, rates = maps(cfg), dry(cfg)
        scores = {
            "val_macro": float(np.mean([_iou(c) for c in final.values()])),
            "fbeta": float(np.mean([fbeta(c) for c in final.values()])),
        }
        scores |= {k: rates[k] for k in ("dry_fp_raw", "dry_fp_final")}
        save(final=scores, postprocess=cfg)
    state_path.unlink()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="output folder of infer_v2")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.source, args.out)


if __name__ == "__main__":
    main()
