import json
import tomllib
from types import SimpleNamespace

import evaluate_v2
import numpy as np
import pytest
import torch
import train
from evaluate_v2 import ARGMAX, TUNED, V1, V2_FP32
from export import export

import data
from floodlens import sentinel
from floodlens.baselines import load_thresholds
from floodlens.metrics import confusion
from floodlens.preprocess import make_input

CHANNELS = tomllib.loads(train.INPUTS.read_text("utf-8"))["stats"]
THRESHOLDS = load_thresholds()
S = 512  # one window instead of nine
LABEL = np.zeros((S, S), "uint8")
LABEL[100:300, 100:300] = 2
WEAK = np.zeros((S, S), bool)
WEAK[300:400, 100:300] = True  # flood the argmax misses and the tuned threshold does not


@pytest.fixture(autouse=True)
def small_tiles(monkeypatch):
    monkeypatch.setattr(data, "SIZE", S)
    monkeypatch.setattr(evaluate_v2, "SHAPE", (7, S, S))


def tile(bands=10):
    """DEV_BANDS: flood falls by 12 dB, `WEAK` by less; GFM sees half of it."""
    post = np.where(LABEL == 2, 70, np.where(WEAK, 127, 150))
    same = np.full((S, S), 150)
    gfm = np.where(LABEL == 2, 1, 0)
    gfm[:, 200:] = 255
    return np.stack([same, same, same, post, LABEL, same, same, same, post, gfm])[:bands].astype(
        "uint8"
    )


def layers(stats=150):
    out = np.zeros(evaluate_v2.SHAPE, "uint8")
    out[:4], out[6] = stats, 1
    out[4, 0, 0] = out[5, 0, 0] = 255  # unknown
    return out


def onnx(path, channels):
    """Flood by post_vh alone, in a 1x1 convolution: p(flood) is 0.5 at code 125, 0.42 at 127."""
    model = torch.nn.Conv2d(channels, 3, 1)
    half = float(make_input(*[data.dequantize(np.full((2, 1, 1), 125, "uint8"))] * 2)[3, 0, 0])
    with torch.no_grad():
        model.weight.zero_()
        model.weight[2, 3] = -6.0
        model.bias = torch.nn.Parameter(torch.tensor([0.0, -9.0, 6.0 * half]))
    return export(model, path, channels)


@pytest.fixture
def mounted(tmp_path, monkeypatch):
    """The mounted outputs of the four notebooks, with two vn_dev tiles of which one has no
    statistics. `run(out, previous)` returns progress.json; `seen` is the order of events."""
    dev = data.split_tiles("vn_dev", 2)
    seen: list[str] = []
    folders = {n: tmp_path / n for n in ("data", "evaluate", "sweep/i1_full", "infer/aux")}
    for folder in folders.values():
        folder.mkdir(parents=True)
    tiles_dir, inferred = folders["data"], tmp_path / "infer"
    data.write_split("val", dict.fromkeys(evaluate_v2.REHEARSAL, tile(5)), tiles_dir)
    data.write_split("vn_dev", dict.fromkeys(dev, tile()), tiles_dir)
    stored = np.stack([LABEL, LABEL * 0 + 1, *layers()[4:]])
    data.write_split("val", dict.fromkeys(evaluate_v2.REHEARSAL, stored), folders["infer/aux"])
    (tiles_dir / "baseline.toml").write_bytes(data.Path("configs/baseline.toml").read_bytes())
    report = {"splits": {"vn_dev": {"wanted": 3, "broken": {"x": "BadTile: gone"}}}}
    (tiles_dir / "data_report.json").write_text(json.dumps(report), "utf-8")

    paths = {
        V1: onnx(folders["evaluate"] / "model-int8.onnx", 4),
        V2_FP32: onnx(folders["sweep/i1_full"] / "model-fp32.onnx", 8),
        "v2_int8": onnx(inferred / "model-int8-per_channel.onnx", 8),
    }
    env = {"settings": {"channels": CHANNELS}}
    (folders["sweep/i1_full"] / "env.json").write_text(json.dumps(env), "utf-8")
    hashes = {n: evaluate_v2._sha256(p) for n, p in paths.items()}
    monkeypatch.setattr(evaluate_v2, "SHA256", hashes)
    tuned = json.loads(evaluate_v2.TUNE.read_text("utf-8")) | {"model_sha256": hashes["v2_int8"]}

    v1 = evaluate_v2.ort.InferenceSession(paths[V1])
    count = evaluate_v2.score_v1(tile(), v1, THRESHOLDS)["all"][V1]
    counts = dict.fromkeys(evaluate_v2.REHEARSAL, count.tolist())
    published = {"flood_iou": evaluate_v2.flood_iou(count), "pixels": 2 * int(count.sum())}
    bodies = {
        "TUNE": tuned,
        "VAL_V1": {"int8_per_channel": counts},
        "PUBLISHED": {"vn_dev": {"scores": {"all": {"int8_per_channel": published}}}},
    }
    for name, body in bodies.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(body), "utf-8")
        monkeypatch.setattr(evaluate_v2, name, tmp_path / f"{name}.json")
    (inferred / "val_per_tile.json").write_text(json.dumps({"overlap_64": counts}), "utf-8")

    def read_tile(names, name):
        assert names == ("stats",)
        seen.append(f"read {name}")
        evaluate_v2.data_aux.USED[name] = {"before": "2024-09-01"}
        if name == dev[1]:
            raise data.BadTile("aux_missing: fewer than 4 passes")
        return layers()[:4]

    monkeypatch.setattr(evaluate_v2.data_aux, "read_tile", read_tile)
    static = np.stack([np.full((S, S), v, "uint8") for v in (40, 0, 0)])
    static[1:, 0, 0] = 255
    monkeypatch.setattr(evaluate_v2.diagnose, "read_aux", lambda t: static)
    monkeypatch.setattr(data, "download", lambda tiles, layers: None)
    monkeypatch.setattr(data, "_catalog", dict)
    real = data.load_split

    def load_split(split, folder, purpose=None):
        seen.append(f"open {split}")
        return real(split, folder, purpose)

    monkeypatch.setattr(data, "load_split", load_split)

    def run(out, previous=None):
        work = tmp_path / out
        monkeypatch.setattr(data, "DEV_LOG", work / "dev_uses.csv")  # as on Kaggle
        args = (tiles_dir, folders["evaluate"], tmp_path / "sweep", inferred, previous)
        return evaluate_v2.main(work, *args)

    return SimpleNamespace(run=run, seen=seen, dev=dev, set=monkeypatch.setattr, tmp=tmp_path)


def result(out):
    return json.loads((out / "evaluate_v2.json").read_text("utf-8"))


def openings(out):
    path = out / "dev_uses.csv"
    return path.read_text("utf-8").count(evaluate_v2.PURPOSE) if path.exists() else 0


def test_the_whole_run(mounted, tmp_path):
    end = mounted.run("out")
    assert end["finished"], end
    got, (good, bare) = result(tmp_path / "out"), mounted.dev
    # the rehearsal first, then the log, then anything of vn_dev
    opening = mounted.seen.index("open vn_dev")
    assert mounted.seen.count("open vn_dev") == 1 and openings(tmp_path / "out") == 1
    assert {s for s in mounted.seen[:opening] if s.startswith("read")} == {
        f"read {t}" for t in evaluate_v2.REHEARSAL
    }
    assert set(mounted.seen[opening + 1 :]) == {f"read {good}", f"read {bare}"}

    assert got["tiles"] == {
        "wanted": 3,
        "judged": 2,
        "dropped": {"x": "BadTile: gone"},
        "fell_back_to_change_rule": [bare],
    }
    assert got["per_tile"][bare]["from"]["missing"].startswith("aux_missing")
    everything = {V1, V2_FP32, ARGMAX, TUNED, "change_rule", "otsu"}
    assert set(got["scores"]["all"]) == set(got["scores"]["with_stats"]) == everything
    assert set(got["scores"]["gfm_judged"]) == everything | {"gfm"}
    assert len({s["pixels"] for s in got["scores"]["all"].values()}) == 1
    # exactly the configurations of the two result files
    dry = json.loads(evaluate_v2.MADE.read_text("utf-8"))["dry_fp"]["postprocess"]
    assert got["postprocess"][V2_FP32] == got["postprocess"][ARGMAX] == dry
    assert (got["postprocess"][TUNED]["temperature"], dry.get("temperature")) == (1.5, None)
    assert got["postprocess"][TUNED]["flood_threshold"] == 0.3 and "flood_threshold" not in dry

    counts = json.loads((tmp_path / "out/per_tile.json").read_text("utf-8"))
    flood = {m: np.array(c)[:, 2].sum() for m, c in counts[good]["all"].items()}
    assert flood[ARGMAX] == flood[V2_FP32] == 200 * 200
    assert flood[TUNED] == 300 * 200  # WEAK too
    assert counts[bare]["all"][TUNED] == counts[bare]["all"][ARGMAX]  # change_rule for both
    event = good.split("-")[0]
    assert got["per_activation"][event]["tiles"] == 2
    assert got["decision"]["int8_accepted"] and got["decision"]["int8_loss"]["value"] == 0


def test_a_failed_rehearsal_leaves_vn_dev_closed(mounted, tmp_path):
    (tmp_path / "VAL_V1.json").write_text(
        json.dumps({"int8_per_channel": dict.fromkeys(evaluate_v2.REHEARSAL, [[S * S]])}), "utf-8"
    )
    end = mounted.run("out")
    assert "rehearsal failed" in end["error"] and not end["finished"]
    assert "open vn_dev" not in mounted.seen and openings(tmp_path / "out") == 0


def test_a_wrong_v1_stops_before_any_number_of_v2(mounted, tmp_path):
    body = json.loads(evaluate_v2.PUBLISHED.read_text("utf-8"))
    body["vn_dev"]["scores"]["all"]["int8_per_channel"]["flood_iou"] -= 0.0011
    evaluate_v2.PUBLISHED.write_text(json.dumps(body), "utf-8")
    end = mounted.run("out")
    assert "control failed" in end["error"] and openings(tmp_path / "out") == 1
    names = {p.name for p in (tmp_path / "out").iterdir()}
    assert names == {"progress.json", "layers", "layers.json", "dev_uses.csv"}
    assert f"read {mounted.dev[0]}" not in mounted.seen


def test_after_a_late_crash_nothing_is_read_again_and_the_opening_is_logged(mounted, tmp_path):
    for name in ("bootstrap_ci", "paired_bootstrap_ci"):  # only slow here
        mounted.set(evaluate_v2.evaluate, name, lambda *a: None)
    real = evaluate_v2.decide
    mounted.set(evaluate_v2, "decide", lambda per_tile: 1 / 0)
    assert "ZeroDivisionError" in mounted.run("one")["error"]
    mounted.set(evaluate_v2, "decide", real)
    mounted.seen.clear()
    assert mounted.run("two", tmp_path / "one")["finished"]
    assert not [s for s in mounted.seen if s.startswith("read")]
    assert openings(tmp_path / "two") == result(tmp_path / "two")["opening"] == 2

    # the third is the last, whatever became of the others
    assert mounted.run("three", tmp_path / "two")["finished"]
    mounted.seen.clear()
    assert "opened 3 times" in mounted.run("four", tmp_path / "three")["error"]
    assert mounted.seen == []


def test_a_failed_read_goes_to_one_more_session(mounted, tmp_path):
    def unreadable(names, tile):
        raise sentinel.ReadFailed("read_failed: rate limited")

    mounted.set(evaluate_v2.data_aux, "read_tile", unreadable)
    mounted.set(data, "WAITS", ())
    one = mounted.run("one")
    assert "left" in one and "error" not in one
    assert "two sessions" in mounted.run("two", tmp_path / "one")["error"]
    assert "open vn_dev" not in mounted.seen


def test_another_kind_of_bad_tile_is_an_error_and_not_a_missing_layer(mounted):
    def wrong(names, tile):
        raise data.BadTile("grid_mismatch")

    mounted.set(evaluate_v2.data_aux, "read_tile", wrong)
    assert "not a missing layer" in mounted.run("out")["error"]


def test_a_pixel_without_an_answer_counts_for_no_method(monkeypatch):
    monkeypatch.setattr(
        evaluate_v2,
        "score_v1",
        lambda t, v1, thresholds: {p: {V1: confusion(LABEL, t[4])} for p in ("all", "gfm_judged")},
    )
    hole = LABEL.copy()
    hole[:10] = 255
    got = evaluate_v2.score(tile(), {ARGMAX: hole, TUNED: LABEL}, None, None)
    assert {c.sum() for c in got["all"].values()} == {(S - 10) * S}
    assert got["gfm_judged"][TUNED].sum() == (S - 10) * 200


@pytest.mark.parametrize(
    "tuned, argmax, fp32, chosen, live",
    [
        (4000, 5000, 5000, TUNED, TUNED),  # not the best: the first that is not blocked
        (3799, 4000, 4000, ARGMAX, ARGMAX),
        (3799, 3799, 3799, V1, V1),
        (3800, 3000, 3000, TUNED, TUNED),  # exactly 0.02 below v1 is not blocked
        (4000, 4000, 4101, TUNED, V1),  # INT8 costs too much: not for live runs
    ],
)
def test_the_ladder(tuned, argmax, fp32, chosen, live):
    def conf(hit):
        c = np.zeros((4, 4), "int64")
        c[2, 2], c[2, 0] = hit, 10_000 - hit
        return c

    hits = {V1: 4000, TUNED: tuned, ARGMAX: argmax, V2_FP32: fp32}
    got = evaluate_v2.decide({"t": {"all": {m: conf(h) for m, h in hits.items()}}})
    assert (got["chosen"], got["live"]) == (chosen, live)
    assert got["ladder"][TUNED]["blocked"] == (tuned < 3800)


def test_statistics_that_cannot_be_made_are_zeros_and_slope_keeps_its_unknowns(monkeypatch):
    def missing(names, tile):
        evaluate_v2.data_aux.USED[tile] = {}
        raise data.BadTile("aux_missing: fewer than 4 passes")

    monkeypatch.setattr(evaluate_v2.data_aux, "read_tile", missing)
    static = np.zeros((3, S, S), "uint8")
    static[:, 0, :3] = [[40, 10, 0], [3, 255, 0], [51, 50, 255]]
    monkeypatch.setattr(evaluate_v2.diagnose, "read_aux", lambda t: static)
    got = evaluate_v2.read_layers("x")
    assert got.shape == evaluate_v2.SHAPE and not got[:4].any()
    assert got[4:, 0, :3].tolist() == [[3, 255, 0], [1, 0, 255], [1, 0, 0]]
