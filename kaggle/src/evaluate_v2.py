"""The one scored look of v2 at `vn_dev` (CPU notebook, Tasks 2B.6 and 2B.7, ADR 0017).

On the same tiles and pixels: v1 INT8 by its live rules, v2 FP32, v2 INT8 by argmax and as tuned,
all four as complete live maps; beside them the raw decisions of v1 INT8 (the published score, a
control), change_rule, Otsu and GFM, counted as in evaluate.py. First everything is rehearsed on
three `val` tiles against the counts of the earlier runs, then `vn_dev` is opened and logged, then
v1 has to repeat its published score, then the layers are read, and only then v2 is scored.
`vn_dev` may only reject: the ladder is tuned, argmax, v1.

per_tile.json has the counts of every tile: `report` makes evaluate_v2.json from it alone, so an
error after it, in a later session too, never opens `vn_dev` again. An error before it does: logged,
and MAX_OPENINGS at most. An error ends the notebook normally, which keeps the output.
"""

import json
import shutil
import time
import traceback
import zlib
from datetime import date
from pathlib import Path
from typing import Any

import data_aux
import diagnose
import evaluate
import numpy as np
import onnxruntime as ort
from infer_v2 import FP32, RUN, _sha256, _write
from session import COMMIT, Session, find, need, work_dir

import data
from floodlens import context, sentinel
from floodlens.baselines import change_rule, load_thresholds
from floodlens.experiments import EPS
from floodlens.infer import classify, probabilities
from floodlens.metrics import confusion, flood_iou
from floodlens.pipeline import MIN_STATS, one_hot
from floodlens.postprocess import load_config, postprocess
from floodlens.preprocess import dequantize, make_input

V1, V1_LIVE = "v1_int8", "v1_int8_live"  # the raw decision, the live map
V2_FP32, ARGMAX, TUNED = "v2_fp32", "v2_int8_argmax", "v2_int8_tuned"
# `postprocess` of v1 in models/production.json, fixed here: that file will change
V1_RULES = {
    "flood_threshold": 0.5,
    "max_slope_deg": 5,
    "min_area_ha": 0.5,
    "seasonal_from": "12-20",
    "seasonal_to": "08-31",
}
SHA256 = {  # of the three model files
    V1: "4ccd00064f9fb20d0768dcf97580e5851fec4cd17d552bc3d1a19ec20361eb4a",
    V2_FP32: FP32,
    "v2_int8": "77bb03957a72a12eb89fa2fd6353e1e02a55f152d89ac4a78409393d9cb6b63a",
}
PUBLISHED = Path("experiments/eval-v1/evaluation.json")  # v1 on vn_dev: the control
VAL_V1 = Path("experiments/eval-v1/val_per_tile.json")
MADE = Path("experiments/infer_v2-i1_full.json")  # dry_fp.postprocess is the argmax rung
RESULT = Path("experiments/evaluate_v2-i1_full.json")  # once it is there, no further look
TUNE = Path("experiments/tune-i1_full.json")  # postprocess is the tuned rung
TOLERANCE = 0.001  # flood IoU of the control
MAX_BELOW_V1 = 0.02  # flood IoU, rule 5 of Phase 2B
REHEARSAL = ("EMSR258-2-1", "EMSR639-1-6", "EMSR772-2-14")  # `val`, much flood and water
MAX_MOVED = 0.002  # share of pixels a rehearsal tile may differ by: other CPUs round INT8 otherwise
PURPOSE = (
    "Phase 2B: v1 INT8 (raw and live rules), v2 i1_full FP32, INT8 argmax and INT8 tuned, scored "
    "once together (ADR 0017)"
)
MAX_OPENINGS = 3
SHAPE = (7, data.SIZE, data.SIZE)  # of the layers: 4 statistics, slope, permanent, cropland
GROUP = 12  # tiles read between two writes
AGAIN = 3600  # seconds before sources that failed after the opening are read again
# the code the stored layers depend on: layers of other code are not taken over
CODE = [f"kaggle/src/{m}.py" for m in ("evaluate_v2", "data_aux", "diagnose", "data")]
CODE += [f"src/floodlens/{m}.py" for m in ("aux_layers", "context", "sentinel", "preprocess")]
UNKNOWN = diagnose.NO_VALUE  # of slope and permanent


# --- the extra layers of a tile


def read_layers(tile: str) -> np.ndarray:
    """SHAPE uint8. Statistics that cannot be made are 0, and the reason is in data_aux.USED."""
    try:
        stats = data_aux.read_tile(("stats",), tile)
    except data.BadTile as e:
        if not str(e).startswith("aux_missing"):
            raise
        data_aux.USED[tile]["missing"] = str(e)
        stats = np.zeros((4, data.SIZE, data.SIZE), "uint8")
    cover, slope, occurrence = diagnose.read_aux(tile)
    permanent = np.where(occurrence == UNKNOWN, UNKNOWN, occurrence > context.PERMANENT_OCCURRENCE)
    rest = np.stack([slope, permanent, cover == context.CROPLAND]).astype("uint8")
    return np.concatenate([stats, rest])


def build(
    tiles: list[str], work: Path, session: Session, fresh: bool = False
) -> dict[str, np.ndarray]:
    """{tile: layers}, read from the sources if `fresh` or if `work` has none of this code.
    Raises ReadFailed when some are left; those that were read are kept."""
    folder, listed = work / "layers", work / "layers.json"
    folder.mkdir(exist_ok=True)
    code = {path: _sha256(Path(path)) for path in CODE}
    # "tiles": tile -> what its statistics were made from; written after the tile's file
    stored = json.loads(listed.read_text("utf-8")) if listed.exists() else {}
    used = stored["tiles"] if stored.get("code") == code else {}

    def keep(got: dict[str, np.ndarray]) -> None:
        for name, layers in got.items():
            (folder / f"{name}.z").write_bytes(zlib.compress(layers.tobytes(), 1))
            used[name] = data_aux.USED[name]
        _write(listed, {"code": code, "tiles": used})

    if todo := [t for t in tiles if fresh or t not in used]:
        try:
            data.download(todo, layers=("label", "validity"))  # the grid of a tile
        except RuntimeError as e:
            if "incomplete" not in str(e):  # an altered file, not the network
                raise
            raise sentinel.ReadFailed(f"read_failed: {e}") from e
        data._catalog()  # once: the reading threads must not all write the file
        left: dict[str, str] = {}
        for i in range(0, len(todo), GROUP):
            broken: dict[str, str] = {}
            group = todo[i : i + GROUP]
            left |= data.read_split(group, read_layers, session, set(), broken, keep)
            if broken:
                raise RuntimeError(f"not a missing layer: {broken}")
        if left:
            raise sentinel.ReadFailed(f"{left}")
    raw = {t: zlib.decompress((folder / f"{t}.z").read_bytes()) for t in tiles}
    return {t: np.frombuffer(b, "uint8").reshape(SHAPE) for t, b in raw.items()}


def build_dev(tiles: list[str], work: Path, session: Session) -> dict[str, np.ndarray]:
    """`build`, trying again while the session has time: another session is another opening."""
    while True:
        try:
            return build(tiles, work, session)
        except sentinel.ReadFailed as e:
            if session.elapsed() + AGAIN > data.LAST_READ:
                raise
            print(f"{e}; again in {AGAIN} s", flush=True)
            time.sleep(AGAIN)


# --- scoring


def stats_share(tile: np.ndarray, layers: np.ndarray) -> float:
    """Share of the pixels with both images that have statistics, as the live path counts it."""
    valid = (tile[:4] > 0).all(axis=0)
    return float((layers[:4] > 0).all(axis=0)[valid].mean())


def live_maps(
    tile: np.ndarray,
    layers: np.ndarray,
    v1: Any,
    models: dict[str, tuple[Any, dict]],
    channels: list[dict],
    thresholds: tuple[float, float],
) -> dict[str, np.ndarray]:
    """{method: class map} by the live path, of V1_LIVE and of the v2 `models`, {method: (session,
    postprocess)}. A tile short of statistics gets change_rule with the rules of the baseline from
    every v2 model; v1 needs none."""
    linear = dequantize(tile[:4])
    pre, post, valid = linear[:2], linear[2:], (tile[:4] > 0).all(axis=0)
    slope, permanent, cropland = layers[4:]
    none = np.zeros(valid.shape, bool)
    ctx = context.Context(
        permanent=permanent == 1,
        cropland=cropland == 1,
        slope=np.where(slope == UNKNOWN, 0, slope),  # unknown is not steep, as in the tuning
        seasonal=np.broadcast_to(none, (len(context.SEASON_MONTHS), *none.shape)),
    )

    def final(prob: np.ndarray, cfg: dict) -> np.ndarray:
        # the vn_dev passes are of September 2024, outside the season rule: the day does not matter
        return postprocess(prob, ctx, date(2000, 1, 1), valid, cfg, seasonal_rule=False)

    out = {V1_LIVE: final(probabilities(v1, make_input(pre, post), V1_RULES), V1_RULES)}
    if stats_share(tile, layers) < MIN_STATS:
        rule = final(one_hot(change_rule(pre, post, *thresholds)), load_config())
        return out | dict.fromkeys(models, rule)
    x = make_input(pre, post, aux={"stats": layers[:4]}, channels=channels)
    return out | {n: final(probabilities(s, x, cfg), cfg) for n, (s, cfg) in models.items()}


def score_v1(tile: np.ndarray, v1: Any, thresholds: tuple[float, float]) -> dict[str, dict]:
    """{pixels: {method: 4x4 confusion}} of v1 and the baselines, as evaluate.py published them."""
    out = evaluate.score_tile(tile, {V1: v1}, thresholds, load_config()["flood_threshold"])
    return {pixels: out[pixels] for pixels in ("all", "gfm_judged")}


def score(tile: np.ndarray, maps: dict[str, np.ndarray], v1: Any, thresholds: Any) -> dict:
    """score_v1 with the live `maps` added; a pixel one of them leaves 255 counts for no method."""
    tile = tile.copy()
    tile[4][np.any([m == data.IGNORE for m in maps.values()], axis=0)] = data.IGNORE
    out = score_v1(tile, v1, thresholds)
    label = np.where((tile[:4] > 0).all(axis=0), tile[4], data.IGNORE)
    judged = np.where(tile[9] == data.IGNORE, data.IGNORE, label)
    for pixels, truth in (("all", label), ("gfm_judged", judged)):
        out[pixels] |= {name: confusion(m, truth) for name, m in maps.items()}
    return out


def decide(per_tile: dict[str, dict]) -> dict:
    """The ladder of ADR 0017 and the INT8 limit of ADR 0014, on all judged pixels."""

    def minus(a: str, b: str) -> dict:
        tiles = [t["all"] for t in per_tile.values()]
        return evaluate.difference([t[a] for t in tiles], [t[b] for t in tiles])

    ladder = {}
    for rung in (TUNED, ARGMAX):
        gap = minus(rung, V1_LIVE)
        blocked = gap["value"] is None or gap["value"] < -MAX_BELOW_V1 - EPS
        ladder[rung] = {"minus_v1_live": gap, "blocked": blocked}
        ladder[rung]["minus_v1_raw_not_deciding"] = minus(rung, V1)
    chosen = next((rung for rung, r in ladder.items() if not r["blocked"]), V1_LIVE)
    # the same rules on both files, so this is the cost of INT8 alone
    loss = minus(V2_FP32, ARGMAX)
    accepted = loss["value"] is not None and evaluate.passes(loss["value"], "vn_dev")
    return {
        "ladder": ladder,
        "max_below_v1": MAX_BELOW_V1,
        "chosen": chosen,
        "int8_loss": loss,
        "int8_limit": evaluate.MAX_LOSS,
        "int8_accepted": accepted,
        "live": chosen if accepted else V1_LIVE,
    }


def report(work: Path) -> dict:
    """evaluate_v2.json from per_tile.json alone."""
    saved = json.loads((work / "per_tile.json").read_text("utf-8"))
    per_tile = {
        n: {p: {m: np.array(c) for m, c in by.items()} for p, by in t.items()}
        for n, t in saved.pop("counts").items()
    }
    share = saved.pop("statistics")
    used = saved.pop("from")
    fell_back = [n for n in per_tile if share[n] < MIN_STATS]
    with_stats = {n: {"with_stats": t["all"]} for n, t in per_tile.items() if n not in fell_back}
    scores = evaluate.summarise(per_tile)
    if fell_back and with_stats:
        scores |= evaluate.summarise(with_stats)
    for by in scores.values():
        for method, row in by.items():
            live = method in (V1_LIVE, V2_FP32, ARGMAX, TUNED)
            row["map"] = "live, after postprocess" if live else "raw decision"
    activations: dict[str, dict] = {}
    for event in sorted({n.split("-")[0] for n in per_tile}):
        own = [t["all"] for n, t in per_tile.items() if n.split("-")[0] == event]
        iou = {m: flood_iou(np.stack([t[m] for t in own]).sum(axis=0)) for m in own[0]}
        activations[event] = {"tiles": len(own), "flood_iou": iou}
    saved["tiles"]["fell_back_to_change_rule"] = fell_back
    result = saved | {
        "decision": decide(per_tile),
        "scores": scores,
        "per_activation": activations,
        "per_tile": {
            n: {"statistics": share[n], "from": used[n]}
            | {"flood_iou": {m: flood_iou(c) for m, c in t["all"].items()}}
            for n, t in per_tile.items()
        },
    }
    _write(work / "evaluate_v2.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "per_tile"}, indent=1), flush=True)
    return result


# --- the run


def rehearse(
    val: dict[str, np.ndarray],
    layers: dict[str, np.ndarray],
    stored: dict[str, np.ndarray],
    counted: dict[str, list],
    v1: Any,
    models: dict[str, tuple[Any, dict]],
    channels: list[dict],
    thresholds: tuple[float, float],
) -> dict:
    """Every step of the scored look on `val`; raises unless it repeats the earlier runs.

    stored: {tile: infer_v2's (label, valid, slope, permanent, cropland)}; counted: {tile: its
    counts of the raw argmax}."""
    published = json.loads(VAL_V1.read_text("utf-8"))["int8_per_channel"]
    out = {}

    def check(what: str, moved: float) -> None:
        out[what] = moved
        if not moved <= MAX_MOVED:
            raise RuntimeError(f"rehearsal failed: {what} differs on {moved:.2%} of the pixels")

    def moved(got: np.ndarray, want: Any) -> float:
        if got.sum() != np.sum(want):
            return 1.0  # other pixels
        return float(np.abs(got - want).sum() / 2 / got.sum())

    for name, tile in val.items():
        # no GFM and no second pair of images on `val`
        tile = np.concatenate([tile, tile[:4], np.full_like(tile[:1], data.IGNORE)])
        if (share := stats_share(tile, layers[name])) < MIN_STATS:
            raise RuntimeError(f"rehearsal failed: {name} has statistics on {share:.1%}")
        check(f"{name} layers", float((layers[name][4:] != stored[name][2:]).mean()))
        got = score(
            tile, live_maps(tile, layers[name], v1, models, channels, thresholds), v1, thresholds
        )
        check(f"{name} v1", moved(got["all"][V1], published[name]))
        linear = dequantize(tile[:4])
        x = make_input(linear[:2], linear[2:], aux={"stats": layers[name][:4]}, channels=channels)
        int8, cfg = models[ARGMAX]
        raw = confusion(classify(probabilities(int8, x, cfg)), tile[4])
        check(f"{name} v2 argmax", moved(raw, counted[name]))

        bare = layers[name].copy()
        bare[:4] = 0  # a tile without statistics
        fell_back = live_maps(tile, bare, v1, models, channels, thresholds)
        c = score(tile, fell_back, v1, thresholds)["all"]
        if not all(np.array_equal(c[m], c[TUNED]) for m in models) or not c[TUNED][:, 2].any():
            raise RuntimeError(f"rehearsal failed: {name} without statistics")
    return out


def opened(work: Path) -> int:
    """Logged openings for this purpose: those in the repo, and those of earlier sessions."""
    rows = set()
    for path in (Path("experiments/dev_uses.csv"), work / "dev_uses.csv"):
        if path.exists():
            rows |= {r for r in path.read_text("utf-8").splitlines() if PURPOSE in r}
    return len(rows)


def run(
    work: Path, session: Session, tiles_dir: Path, scored: Path, swept: Path, inferred: Path
) -> dict:
    if (work / "per_tile.json").exists():
        print("scored in an earlier session: nothing is opened again", flush=True)
        return report(work)
    # --- every input, before anything slow
    paths = {V1: scored / "model-int8.onnx", V2_FP32: swept / RUN / "model-fp32.onnx"}
    paths["v2_int8"] = inferred / "model-int8-per_channel.onnx"
    for name, path in paths.items():
        if (got := _sha256(path)) != SHA256[name]:
            raise RuntimeError(f"{path} is another model: {got}")
    thresholds = load_thresholds()
    if load_thresholds(tiles_dir / "baseline.toml") != thresholds:
        raise RuntimeError("configs/baseline.toml is not the one of the tiles")
    tuned = json.loads(TUNE.read_text("utf-8"))
    if tuned["model_sha256"] != SHA256["v2_int8"]:
        raise RuntimeError(f"{TUNE} is of another model")
    argmax = json.loads(MADE.read_text("utf-8"))["dry_fp"]["postprocess"]
    rules = {V2_FP32: argmax, ARGMAX: argmax, TUNED: tuned["postprocess"]}
    env = json.loads((swept / RUN / "env.json").read_text("utf-8"))
    channels = env["settings"]["channels"]
    control = json.loads(PUBLISHED.read_text("utf-8"))["vn_dev"]["scores"]["all"]
    control = control["int8_per_channel"]
    if (before := opened(work)) >= MAX_OPENINGS:
        raise RuntimeError(f"vn_dev was opened {before} times for this without a result: v1 stays")
    sessions = {name: ort.InferenceSession(path) for name, path in paths.items()}
    v1 = sessions[V1]
    models = {name: (sessions["v2_int8"], cfg) for name, cfg in rules.items()}
    models[V2_FP32] = (sessions[V2_FP32], argmax)
    dropped = json.loads((tiles_dir / "data_report.json").read_text("utf-8"))["splits"]["vn_dev"]

    # --- the rehearsal: nothing of vn_dev yet
    val, stored = (
        {n: tiles[n] for n in REHEARSAL}
        for tiles in (data.load_split("val", f) for f in (tiles_dir, inferred / "aux"))
    )
    counted = json.loads((inferred / "val_per_tile.json").read_text("utf-8"))["overlap_64"]
    layers = build(list(REHEARSAL), work, session, fresh=True)
    rehearsed = rehearse(val, layers, stored, counted, v1, models, channels, thresholds)
    print(f"rehearsal passed after {session.elapsed():.0f} s: {rehearsed}", flush=True)

    # --- vn_dev
    dev = data.load_split("vn_dev", tiles_dir, purpose=PURPOSE)
    print("logged:", data.DEV_LOG.read_text("utf-8").splitlines()[-1], flush=True)
    alone = [score_v1(tile, v1, thresholds)["all"][V1] for tile in dev.values()]
    total = np.stack(alone).sum(axis=0)
    got = flood_iou(total)
    if (
        got is None
        or abs(got - control["flood_iou"]) > TOLERANCE
        or total.sum() != control["pixels"]
    ):
        raise RuntimeError(
            f"control failed: v1 has flood IoU {got} on {total.sum()} pixels, published "
            f"{control['flood_iou']} on {control['pixels']}"
        )
    print(f"control: v1 flood IoU {got:.5f} ({session.elapsed():.0f} s)", flush=True)
    layers = build_dev(list(dev), work, session)
    print(f"layers of {len(dev)} tiles after {session.elapsed():.0f} s", flush=True)

    counts = {}
    for n, tile in dev.items():
        maps = live_maps(tile, layers[n], v1, models, channels, thresholds)
        by = score(tile, maps, v1, thresholds)
        counts[n] = {p: {m: c.tolist() for m, c in of.items()} for p, of in by.items()}
    used = json.loads((work / "layers.json").read_text("utf-8"))["tiles"]
    raw = "raw decision, no slope, size or permanent water rule"
    saved = {
        "run": RUN,
        "commit": COMMIT,
        "models": SHA256,
        "postprocess": {V1: f"{raw}, flood_threshold 0.5", V1_LIVE: V1_RULES}
        | rules
        | {"change_rule, otsu, gfm": raw},
        "change_rule": thresholds,
        "opening": before + 1,
        "rehearsal": rehearsed,
        "control": {"flood_iou": got, "published": control["flood_iou"], "tolerance": TOLERANCE},
        "tiles": {
            "wanted": dropped["wanted"],
            "judged": len(dev),
            "dropped": dropped["broken"],
        },
        "statistics": {n: stats_share(tile, layers[n]) for n, tile in dev.items()},
        "from": {n: used[n] for n in dev},
        "counts": counts,
    }
    tmp = work / "per_tile.tmp"
    tmp.write_text(json.dumps(saved) + "\n", "utf-8", newline="\n")
    tmp.replace(work / "per_tile.json")
    return report(work)


def main(
    work: Path | None = None,
    tiles_dir: Path | None = None,
    scored: Path | None = None,
    swept: Path | None = None,
    inferred: Path | None = None,
    previous: Path | None = None,
) -> dict:
    """progress.json of the session."""
    previous = previous or find("evaluate_v2")
    work = work or work_dir("evaluate_v2")
    work.mkdir(parents=True, exist_ok=True)
    before = json.loads((previous / "progress.json").read_text("utf-8")) if previous else {}
    session = Session(work, "evaluate_v2", number=before.get("session", 0) + 1)
    session.write(finished=False)
    try:
        if RESULT.exists() or before.get("finished"):
            raise RuntimeError("v2 has its score on vn_dev: it is not opened again")
        if previous and previous != work:
            if (previous / "layers").is_dir():
                shutil.copytree(previous / "layers", work / "layers", copy_function=shutil.copyfile)
            # the log goes on, it is never replaced
            for name in ("layers.json", "dev_uses.csv", "per_tile.json"):
                if (previous / name).exists():
                    shutil.copyfile(previous / name, work / name)
        folders = (tiles_dir or need("data"), scored or need("evaluate"), swept or need("sweep"))
        run(work, session, *folders, inferred or need("infer_v2"))
    except sentinel.ReadFailed as e:
        # once: the next session reads the rest. Twice: an "error" stops scripts/kaggle_run.py
        traceback.print_exc()
        again = {"error": f"unreadable in two sessions: {e}"} if "left" in before else {}
        session.write(finished=False, left=str(e), **again)
    except Exception as e:  # returning keeps the output
        traceback.print_exc()
        session.write(finished=False, error=f"{type(e).__name__}: {e}")
    else:
        session.write(finished=True)
    return json.loads((work / "progress.json").read_text("utf-8"))


if __name__ == "__main__":
    main()
