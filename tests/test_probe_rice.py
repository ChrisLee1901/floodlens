import json
from datetime import UTC, datetime

import numpy as np
import probe_rice
import pytest

from floodlens import aux_layers, production, sentinel
from floodlens.context import Context
from floodlens.postprocess import load_config
from floodlens.preprocess import make_input
from floodlens.types import CLASSES, Area


def context(shape, cropland, seasonal=False):
    return Context(
        permanent=np.zeros(shape, bool),
        cropland=np.broadcast_to(cropland, shape).copy(),
        slope=np.zeros(shape, "uint8"),
        seasonal=np.full((9, *shape), seasonal),
    )


def test_passes_are_the_locked_dry_eval_rows():
    scenes = probe_rice.passes()
    assert len(scenes) == 8
    assert {s.acquired.year for s in scenes} == {2026}
    assert scenes[0].id == "hue_20260115T1056_55"
    assert len(scenes[0].items) == 2


def test_raw_counts_flood_on_valid_cropland_and_final_drops_the_seasonal():
    shape = (40, 40)
    flood = np.zeros(shape, bool)
    flood[:10, :10] = True  # cropland
    flood[:10, 30:] = True  # not cropland
    cropland = np.zeros(shape, bool)
    cropland[:, :20] = True
    ctx = context(shape, cropland)
    ctx.permanent[20:22, :20] = True  # 40 cropland pixels of permanent water do not count
    valid = np.ones(shape, bool)
    valid[39] = False  # 20 cropland pixels without an image do not count either
    day = datetime(2026, 1, 15, tzinfo=UTC).date()
    n = 800 - 40 - 20
    got = probe_rice.count(probe_rice.one_hot(flood), ctx, day, valid)
    assert got == {"cropland": n, "raw": 100, "final": 100}
    ctx.seasonal[1, :5] = True  # January
    got = probe_rice.count(probe_rice.one_hot(flood), ctx, day, valid)
    assert got == {"cropland": n, "raw": 100, "final": 50}


def test_rates_are_pooled_over_passes_not_averaged():
    rows = [
        {"cropland": 100, "raw": 10, "final": 0},
        {"cropland": 900, "raw": 10, "final": 5},
    ]
    assert probe_rice.pooled(rows) == {
        "cropland": 1000,
        "raw": 20,
        "final": 5,
        "dry_fp_raw": pytest.approx(0.02),
        "dry_fp_final": pytest.approx(0.005),
    }


def test_no_valid_cropland_is_not_a_zero_rate():
    got = probe_rice.pooled([{"cropland": 0, "raw": 0, "final": 0}])
    assert got["dry_fp_raw"] is None


STATS = [
    {"name": "diff_vv", "min": -10.0, "max": 10.0},
    {"name": "z_vh", "min": -5.0, "max": 5.0},
]

CFG = load_config()


class Session:
    """Stands in for onnxruntime.InferenceSession; keeps what the model was given."""

    def __init__(self, channels):
        self.name, self.shape, self.seen = "input", ["n", channels, 512, 512], []

    def get_inputs(self):
        return [self]

    def run(self, _, feed):
        self.seen.append(feed["input"][0])
        return [np.zeros((1, 3, 512, 512), "float32")]


def test_channels_come_from_the_env_json_beside_the_model(tmp_path):
    model, env = tmp_path / "model-fp32.onnx", tmp_path / "env.json"
    assert probe_rice.channels_of(model, Session(4)) == []  # a released file stands alone
    env.write_text(json.dumps({"settings": {"pre": True}}), "utf-8")  # v1
    assert probe_rice.channels_of(model, Session(4)) == []
    with pytest.raises(ValueError, match="takes 6 channels"):  # never scored on a guess
        probe_rice.channels_of(model, Session(6))
    env.write_text(json.dumps({"settings": {"aux": ["stats"], "channels": STATS}}), "utf-8")
    assert probe_rice.channels_of(model, Session(6)) == STATS


def test_each_model_gets_its_own_channels_from_the_layers_of_the_pass(monkeypatch):
    area = Area("a", "a", "a", (108.0, 15.0, 108.1, 15.1), 32649)
    scene = probe_rice.passes()[0]
    shape = (512, 512)
    rng = np.random.default_rng(0)
    images = {k: rng.uniform(0.001, 0.3, (2, *shape)).astype("float32") for k in ("pre", "post")}
    codes = {"stats": rng.integers(0, 256, (4, *shape), "uint8")}
    past = ["one", "two"]
    read, asked = [], []

    def read_scene(s, _):
        read.append(s)
        return images["post" if s is scene else "pre"]

    def load_aux(names, *place):
        asked.append((list(names), place, list(read)))
        return codes

    monkeypatch.setattr(sentinel, "read_scene", read_scene)
    monkeypatch.setattr(aux_layers, "load_aux", load_aux)
    monkeypatch.setattr(aux_layers, "reference_passes", lambda *a: past)
    monkeypatch.setattr(probe_rice, "find_reference", lambda *a: scene_before)
    scene_before = probe_rice.passes()[1]
    monkeypatch.setattr(probe_rice.context, "load", lambda *a: context(shape, True))
    gfm = np.full(shape, CLASSES["nodata"], "uint8")
    monkeypatch.setattr(probe_rice.fetch_gfm, "fetch", lambda *a: (gfm,))

    v1, new = Session(4), Session(6)
    probe_rice.score_pass(scene, area, {"v1": (v1, [], CFG), "new": (new, STATS, CFG)})
    # the passes of the statistics are read one by one before all are held at once
    assert asked == [(["stats"], (area, scene), past)]
    plain = make_input(images["pre"], images["post"])
    np.testing.assert_array_equal(v1.seen[0], plain)
    want = make_input(images["pre"], images["post"], aux=codes, channels=STATS)
    assert want.shape[0] == 6
    np.testing.assert_array_equal(new.seen[0], want)

    asked.clear()
    probe_rice.score_pass(scene, area, {"v1": (v1, [], CFG)})
    assert asked == []  # a 4-channel model needs no layer


def test_land_cover_channels_come_from_the_static_layer_of_the_pass(monkeypatch):
    """The path of i2: one-hot WorldCover, next to a model that needs no layer."""
    area = Area("a", "a", "a", (108.0, 15.0, 108.1, 15.1), 32649)
    scene = probe_rice.passes()[0]
    shape = (512, 512)
    image = np.full((2, *shape), 0.05, "float32")
    static = np.zeros((3, *shape), "uint8")
    static[0, :256] = 40  # cropland above, 80 (water) below
    static[0, 256:] = 80
    asked = []
    monkeypatch.setattr(sentinel, "read_scene", lambda *a: image)
    monkeypatch.setattr(aux_layers, "load_aux", lambda n, *a: asked.append(n) or {"static": static})
    monkeypatch.setattr(probe_rice, "find_reference", lambda *a: scene)
    monkeypatch.setattr(probe_rice.context, "load", lambda *a: context(shape, True))
    monkeypatch.setattr(probe_rice.fetch_gfm, "fetch", lambda *a: (np.zeros(shape, "uint8"),))
    cover = [{"name": n, "min": 0.0, "max": 1.0} for n in ("cropland", "wetland_water")]
    v1, new = Session(4), Session(6)
    probe_rice.score_pass(scene, area, {"v1": (v1, [], CFG), "i2": (new, cover, CFG)})
    assert asked == [["static"]]
    assert v1.seen[0].shape == (4, *shape)
    on, off = new.seen[0][4:, 0, 0], new.seen[0][4:, 511, 0]
    np.testing.assert_array_equal(on, [2.0, -2.0])
    np.testing.assert_array_equal(off, [-2.0, 2.0])


def test_each_model_is_scored_with_its_own_postprocess(monkeypatch):
    area = Area("a", "a", "a", (108.0, 15.0, 108.1, 15.1), 32649)
    scene, shape = probe_rice.passes()[0], (512, 512)
    monkeypatch.setattr(sentinel, "read_scene", lambda *a: np.full((2, *shape), 0.05, "float32"))
    monkeypatch.setattr(probe_rice, "find_reference", lambda *a: scene)
    monkeypatch.setattr(probe_rice.context, "load", lambda *a: context(shape, True))
    monkeypatch.setattr(probe_rice.fetch_gfm, "fetch", lambda *a: (np.zeros(shape, "uint8"),))

    class Unsure(Session):
        def run(self, _, feed):
            p = np.array([0.35, 0.2, 0.45], "float32").reshape(1, 3, 1, 1)
            return [np.broadcast_to(np.log(p), (1, 3, 512, 512))]

    argmax = {k: v for k, v in CFG.items() if k != "flood_threshold"}
    models = {"half": (Unsure(4), [], CFG), "argmax": (Unsure(4), [], argmax)}
    kept = []
    row = probe_rice.score_pass(scene, area, models, keep=lambda *a: kept.append((dict(a[0]), *a)))
    scores = row["scores"]["all"]
    assert (scores["half"]["raw"], scores["argmax"]["raw"]) == (0, 512 * 512)
    ((probs, _, ctx, valid),) = kept
    assert list(probs) == ["half", "argmax"] and probs["half"].shape == (3, *shape)
    assert ctx.slope.shape == shape and valid.all()


def test_the_released_file_brings_its_rules_from_production_json(monkeypatch):
    spec = production.load() | {"sha256": "a" * 64, "postprocess": {"flood_threshold": 0.35}}
    monkeypatch.setattr(production, "load", lambda: spec)
    assert probe_rice.rules_of("a" * 64) == {"flood_threshold": 0.35}
    assert probe_rice.rules_of("b" * 64) == load_config()
