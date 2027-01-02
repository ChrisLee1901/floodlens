import hashlib
import json
from dataclasses import replace
from datetime import UTC, date, datetime

import build_aux
import numpy as np
import pytest
import rasterio
from onnx import TensorProto, helper

from floodlens import aux_layers, cli, context, pipeline, production, sentinel
from floodlens.context import Context
from floodlens.postprocess import load_config
from floodlens.preprocess import DB_RANGE
from floodlens.types import Area, Scene

AREA = Area("t", "t", "t", (105.0, 16.0, 105.003, 16.003), 32648)
SHAPE = sentinel.grid(AREA)[1]
SCENE = Scene("t_post", "t", datetime(2025, 11, 7, 22, tzinfo=UTC), "s1a", 18, ("post",))
BEFORE = Scene("t_pre", "t", datetime(2025, 10, 14, 22, tzinfo=UTC), "s1a", 18, ("pre",))

RULE = {"name": "change-rule-v1", "kind": "rule", "url": None, "sha256": None}
RADAR = [
    {"name": n, "min": DB_RANGE[0], "max": DB_RANGE[1]}
    for n in ("pre_vv", "pre_vh", "post_vv", "post_vh")
]
STATS = [
    {"name": n, "min": -r, "max": r}
    for n, r in (("diff_vv", 10.0), ("diff_vh", 10.0), ("z_vv", 5.0), ("z_vh", 5.0))
]


@pytest.fixture(autouse=True)
def models(monkeypatch, tmp_path_factory):
    monkeypatch.setattr(production, "CACHE", tmp_path_factory.mktemp("models"))
    monkeypatch.setattr(sentinel.time, "sleep", lambda _: None)


def onnx_model(folder, flood, channels=(), **rules):
    """A real one-layer ONNX whose flood logit is `flood` (one weight per input channel) times x;
    the logits of the other two classes are 0."""
    k = 4 + len(channels)
    weights = [0.0] * (2 * k) + [float(w) for w in flood]
    node = helper.make_node("Conv", ["input", "w"], ["logits"])
    graph = helper.make_graph(
        [node],
        "tiny",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["n", k, 512, 512])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["n", 3, 512, 512])],
        [helper.make_tensor("w", TensorProto.FLOAT, [3, k, 1, 1], weights)],
    )
    proto = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    path = folder / "release.onnx"
    path.write_bytes(proto.SerializeToString())
    return {
        "name": "tiny",
        "kind": "onnx",
        "url": path.as_uri(),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "inputs": [*RADAR, *channels],
        "postprocess": load_config() | rules,
    }


def image(vh_db, cover=1.0):
    """(2, H, W) linear, uniform; rows below `cover` of the height have no image."""
    out = np.full((2, *SHAPE), 10 ** (vh_db / 10), dtype="float32")
    out[:, int(SHAPE[0] * cover) :] = np.nan
    return out


def fake(monkeypatch, pre=None, post=None, reference: Scene | None = BEFORE):
    images = {"t_pre": image(-12) if pre is None else pre,
              "t_post": image(-25) if post is None else post}  # fmt: skip
    none = np.zeros(SHAPE, dtype=bool)
    ctx = Context(none, none, np.zeros(SHAPE, "uint8"), np.zeros((9, *SHAPE), bool))
    monkeypatch.setattr(context, "load", lambda area, year: ctx)
    monkeypatch.setattr(sentinel, "find_scenes", lambda *a: [BEFORE, SCENE])
    monkeypatch.setattr(sentinel, "pick_reference", lambda *a: reference)
    monkeypatch.setattr(sentinel, "read_scene", lambda scene, area: images[scene.id])


def no_map(result, out):
    assert (result.flood_km2, result.seasonal_km2, result.permanent_km2) == (None, None, None)
    assert result.files == {}
    saved = json.loads((out / result.scene_id / "pass.json").read_text("utf-8"))
    assert saved["status"] == "no_data" and saved["flood_km2"] is None


def test_newly_dark_land_is_flood(monkeypatch, tmp_path):
    fake(monkeypatch)
    r = pipeline.run_pass(AREA, SCENE, tmp_path, RULE)
    assert (r.status, r.reasons, r.model) == ("ok", (), "change-rule-v1")
    assert r.reference_id == "t_pre" and r.valid_fraction == 1.0 and r.rule_iou is None
    assert r.flood_km2 == pytest.approx(SHAPE[0] * SHAPE[1] / 10_000)
    path = tmp_path / "t_post" / "mask.tif"
    assert r.files == {"mask.tif": hashlib.sha256(path.read_bytes()).hexdigest()}
    with rasterio.open(path) as src:
        assert src.transform == sentinel.grid(AREA)[0] and src.crs.to_epsg() == AREA.epsg
        assert (src.read(1) == 2).all()


def test_no_reference_is_no_data(monkeypatch, tmp_path):
    fake(monkeypatch, reference=None)
    r = pipeline.run_pass(AREA, SCENE, tmp_path, RULE)
    assert (r.status, r.reasons, r.reference_id) == ("no_data", ("no_reference",), None)
    no_map(r, tmp_path)


@pytest.mark.parametrize("images", [{"post": image(-25, cover=0)}, {"pre": image(-12, cover=0)}])
def test_no_common_pixel_is_no_data_not_no_reference(monkeypatch, tmp_path, images):
    # pick_reference also gives None for a pass without imagery: that must not be the reason
    fake(monkeypatch, reference=None if "post" in images else BEFORE, **images)
    r = pipeline.run_pass(AREA, SCENE, tmp_path, RULE)
    assert (r.status, r.reasons, r.valid_fraction) == ("no_data", ("low_coverage",), 0.0)
    no_map(r, tmp_path)


def test_coverage_under_60_percent_is_low_confidence(monkeypatch, tmp_path):
    fake(monkeypatch, post=image(-25, cover=0.5))
    r = pipeline.run_pass(AREA, SCENE, tmp_path, RULE)
    assert (r.status, r.reasons) == ("low_confidence", ("low_coverage",))
    assert r.valid_fraction == pytest.approx(int(SHAPE[0] * 0.5) / SHAPE[0])
    assert r.flood_km2 == pytest.approx(int(SHAPE[0] * 0.5) * SHAPE[1] / 10_000)


@pytest.mark.parametrize(
    "module, name, error, reason",
    [
        (sentinel, "find_scenes", sentinel.ReadFailed, "read_failed"),
        (sentinel, "pick_reference", sentinel.ReadFailed, "read_failed"),
        (sentinel, "read_scene", sentinel.ReadFailed, "read_failed"),
        (context, "load", context.MissingAux, "aux_missing"),
    ],
)
def test_failures_are_no_data(monkeypatch, tmp_path, module, name, error, reason):
    fake(monkeypatch)

    def boom(*a):
        raise error("boom")

    monkeypatch.setattr(module, name, boom)
    r = pipeline.run_pass(AREA, SCENE, tmp_path, RULE)
    assert (r.status, r.reasons) == ("no_data", (reason,))
    no_map(r, tmp_path)


def test_a_rerun_that_fails_removes_the_old_mask(monkeypatch, tmp_path):
    fake(monkeypatch)
    pipeline.run_pass(AREA, SCENE, tmp_path, RULE)
    fake(monkeypatch, reference=None)
    pipeline.run_pass(AREA, SCENE, tmp_path, RULE)
    assert not (tmp_path / "t_post" / "mask.tif").exists()


def test_cli_runs_every_pass_of_the_window(monkeypatch, tmp_path, capsys):
    asked, ran = [], []

    def find(area, start, end):
        asked.append((area.id, start, end))
        return [SCENE]

    monkeypatch.setattr(sentinel, "load_areas", lambda: {"t": AREA})
    monkeypatch.setattr(sentinel, "find_scenes", find)
    fake_result = pipeline._no_data(SCENE, "read_failed")
    monkeypatch.setattr(
        pipeline, "run_pass", lambda a, s, out, m: ran.append((out, m)) or fake_result
    )
    args = ["run", "--area", "t", "--since", "2025-11-07", "--until", "2025-11-08"]
    cli.main([*args, "--out", str(tmp_path)])
    assert asked == [("t", date(2025, 11, 7), date(2025, 11, 8))]
    assert ran == [(tmp_path, production.load())]
    assert "no_data" in capsys.readouterr().out


def test_cli_says_when_there_is_no_pass(monkeypatch, capsys):
    monkeypatch.setattr(sentinel, "load_areas", lambda: {"t": AREA})
    monkeypatch.setattr(sentinel, "find_scenes", lambda *a: [])
    cli.main(["run", "--area", "t", "--since", "2025-11-07"])
    assert "no pass" in capsys.readouterr().out


def test_an_unexpected_error_leaves_no_old_result(monkeypatch, tmp_path):
    fake(monkeypatch)
    pipeline.run_pass(AREA, SCENE, tmp_path, RULE)

    def boom(*a):
        raise OSError("disk full")

    monkeypatch.setattr(pipeline, "_write_mask", boom)
    with pytest.raises(OSError):
        pipeline.run_pass(AREA, SCENE, tmp_path, RULE)
    assert list((tmp_path / "t_post").iterdir()) == []


@pytest.mark.parametrize("day, year", [(date(2026, 11, 30), 2026), (date(2026, 12, 25), 2027)])
def test_december_uses_the_season_it_belongs_to(monkeypatch, tmp_path, day, year):
    fake(monkeypatch)
    ctx, asked = context.load(AREA, 2026), []
    monkeypatch.setattr(context, "load", lambda area, y: asked.append(y) or ctx)
    acquired = datetime(day.year, day.month, day.day, tzinfo=UTC)
    dark = {"t_post": -25, "t_pre": -12}
    monkeypatch.setattr(sentinel, "read_scene", lambda s, a: image(dark[s.id]))
    pipeline.run_pass(AREA, replace(SCENE, acquired=acquired), tmp_path, RULE)
    assert asked == [year]


def test_cli_goes_on_after_a_broken_pass_and_exits_non_zero(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(sentinel, "load_areas", lambda: {"t": AREA})
    monkeypatch.setattr(sentinel, "find_scenes", lambda *a: [BEFORE, SCENE])

    def run(area, scene, out, model):
        if scene is BEFORE:
            raise OSError("disk full")
        return pipeline._no_data(scene, "no_reference")

    monkeypatch.setattr(pipeline, "run_pass", run)
    with pytest.raises(SystemExit) as stop:
        cli.main(["run", "--area", "t", "--since", "2025-10-01", "--out", str(tmp_path)])
    printed = capsys.readouterr().out
    assert stop.value.code == 1 and "disk full" in printed and "no_reference" in printed


def test_the_production_rule_entry_is_a_plain_ok(monkeypatch, tmp_path):
    fake(monkeypatch)
    r = pipeline.run_pass(AREA, SCENE, tmp_path, RULE | {"name": "rule-v9"})
    assert (r.status, r.reasons, r.model) == ("ok", (), "rule-v9")


def read_mask(out):
    with rasterio.open(out / "t_post" / "mask.tif") as src:
        return src.read(1)


def test_an_onnx_model_maps_the_pass_with_its_own_threshold(monkeypatch, tmp_path):
    # VH -25 dB is -1.23 standardised: a flood logit of 1.23, probability 0.63 against 0.18, 0.18
    fake(monkeypatch, post=image(-25, cover=0.8))
    model = onnx_model(tmp_path, [0, 0, 0, -1])
    top = int(SHAPE[0] * 0.8)
    r = pipeline.run_pass(AREA, SCENE, tmp_path, model)
    assert (r.status, r.reasons, r.model) == ("ok", (), "tiny")
    mask = read_mask(tmp_path)
    assert (mask[:top] == 2).all() and (mask[top:] == 255).all()  # no image is never "no flood"
    assert r.valid_fraction == pytest.approx(top / SHAPE[0])
    strict = onnx_model(tmp_path, [0, 0, 0, -1], flood_threshold=0.7)
    r = pipeline.run_pass(AREA, SCENE, tmp_path, strict)
    assert r.flood_km2 == 0 and (read_mask(tmp_path)[:top] == 0).all()
    hot = onnx_model(tmp_path, [0, 0, 0, -1], flood_threshold=0.7, temperature=0.5)
    assert (pipeline.run_pass(AREA, SCENE, tmp_path, hot).flood_km2 or 0) > 0


def test_pixels_the_model_gives_nan_for_are_missing_not_dry(monkeypatch, tmp_path):
    fake(monkeypatch)
    model = onnx_model(tmp_path, [0, 0, 0, float("nan")])
    r = pipeline.run_pass(AREA, SCENE, tmp_path, model)
    assert (r.status, r.reasons, r.model) == ("no_data", ("low_coverage",), "tiny")
    no_map(r, tmp_path)


def stats(monkeypatch, folder, have):
    """Published statistics equal to the "before" image on the first `have` of the rows, none
    below; not published at all for 0. Afterwards nothing can compute them."""
    db = np.full((4, *SHAPE), np.nan, "float32")
    db[:2, : round(SHAPE[0] * have)] = -12
    db[2:, : round(SHAPE[0] * have)] = 1
    monkeypatch.setattr(context, "AUX", folder / "aux")
    monkeypatch.setattr(context, "CONFIG", folder / "prebuilt.toml")
    context.CONFIG.write_text("")
    monkeypatch.setattr(build_aux, "URL", (folder / "gone").as_uri() + "/{area}-{key}.npz")
    path = None
    if have:
        monkeypatch.setattr(aux_layers, "reference_stats", lambda *a: db)
        path = aux_layers.save_stats(AREA, 18, date(2025, 11, 1))
        build_aux.record("t", "stats-18-2025-11", hashlib.sha256(path.read_bytes()).hexdigest())

    def never(*a):
        raise AssertionError("a live run computed statistics")

    monkeypatch.setattr(aux_layers, "reference_stats", never)
    return path


def test_an_eight_channel_model_gets_the_statistics(monkeypatch, tmp_path):
    fake(monkeypatch)
    stats(monkeypatch, tmp_path, 0.95)
    # only the channel diff_vh speaks: -25 - -12 dB is clipped to -10, which is -2 to the model
    model = onnx_model(tmp_path, [0] * 5 + [-1, 0, 0], STATS)
    r = pipeline.run_pass(AREA, SCENE, tmp_path, model)
    assert (r.status, r.reasons, r.model) == ("ok", (), "tiny")
    cut = round(SHAPE[0] * 0.95)
    mask = read_mask(tmp_path)
    assert (mask[:cut] == 2).all() and (mask[cut:] == 0).all()


def falls_back(r, out, *reasons):
    assert (r.status, r.reasons, r.model) == ("low_confidence", reasons, "change-rule-v1")
    assert r.flood_km2 > 0 and (read_mask(out) != 0).all()


@pytest.mark.parametrize("have", [0, 0.8])
def test_statistics_missing_or_under_90_percent_fall_back_to_the_rule(monkeypatch, tmp_path, have):
    fake(monkeypatch)
    stats(monkeypatch, tmp_path, have)
    model = onnx_model(tmp_path, [0] * 8, STATS)  # would say "no flood"
    falls_back(pipeline.run_pass(AREA, SCENE, tmp_path, model), tmp_path, "aux_missing")


def test_statistics_are_counted_on_valid_pixels_only(monkeypatch, tmp_path):
    fake(monkeypatch, post=image(-25, cover=0.8))
    stats(monkeypatch, tmp_path, 0.8)
    model = onnx_model(tmp_path, [0] * 8, STATS)
    assert pipeline.run_pass(AREA, SCENE, tmp_path, model).model == "tiny"


def test_altered_statistics_count_as_missing(monkeypatch, tmp_path):
    fake(monkeypatch)
    path = stats(monkeypatch, tmp_path, 1)
    assert path
    path.write_bytes(path.read_bytes() + b"x")  # and the release cannot be reached
    model = onnx_model(tmp_path, [0] * 8, STATS)
    falls_back(pipeline.run_pass(AREA, SCENE, tmp_path, model), tmp_path, "aux_missing")


def test_a_layer_that_cannot_be_read_falls_back_to_the_rule(monkeypatch, tmp_path):
    fake(monkeypatch, post=image(-25, cover=0.5))

    def fail(*a):
        raise sentinel.ReadFailed("read_failed: timeout")

    monkeypatch.setattr(aux_layers, "_static", fail)
    model = onnx_model(tmp_path, [0] * 5, [{"name": "slope", "min": 0.0, "max": 30.0}])
    r = pipeline.run_pass(AREA, SCENE, tmp_path, model)
    falls_back(r, tmp_path, "low_coverage", "aux_missing")


@pytest.mark.parametrize("broken", [{"url": None}, {"sha256": "0" * 64}, {"url": "file:///no"}])
def test_a_missing_or_altered_model_file_falls_back_to_the_rule(monkeypatch, tmp_path, broken):
    fake(monkeypatch)
    model = onnx_model(tmp_path, [0] * 4) | broken
    falls_back(pipeline.run_pass(AREA, SCENE, tmp_path, model), tmp_path, "model_missing")


@pytest.mark.parametrize("reason", ["model_missing", "aux_missing"])
def test_the_fallback_uses_the_rules_of_the_baseline(monkeypatch, tmp_path, reason):
    fake(monkeypatch)
    stats(monkeypatch, tmp_path, 0)
    # the failed model's own rules would drop every cluster
    model = onnx_model(tmp_path, [0] * 8, STATS, min_area_ha=1e6)
    if reason == "model_missing":
        model["url"] = None
    falls_back(pipeline.run_pass(AREA, SCENE, tmp_path, model), tmp_path, reason)


def half_bright(bright):
    """The "before" image: dry on the top `bright` share of the rows, water-dark below."""
    pre = image(-25)
    pre[:, : round(SHAPE[0] * bright)] = 10 ** (-12 / 10)
    return pre


@pytest.mark.parametrize("bright, flagged", [(0.0, True), (0.1, True), (0.6, False), (1.0, False)])
def test_a_large_flood_the_rule_does_not_see_is_low_confidence(
    monkeypatch, tmp_path, bright, flagged
):
    # the model calls every dark pixel flood; change_rule only those that were dry before
    fake(monkeypatch, pre=half_bright(bright))
    monkeypatch.setattr(pipeline, "KM2_PER_PIXEL", 0.1)  # the tiny area counts as ~100 km2
    r = pipeline.run_pass(AREA, SCENE, tmp_path, onnx_model(tmp_path, [0, 0, 0, -1]))
    assert r.rule_iou == pytest.approx(bright, abs=0.1)
    expected = ("low_confidence", ("rule_disagreement",)) if flagged else ("ok", ())
    assert (r.status, r.reasons) == expected
    assert r.flood_km2 > 5 and (read_mask(tmp_path) == 2).all()  # the map itself is unchanged


def test_a_small_flood_is_not_flagged_for_disagreeing(monkeypatch, tmp_path):
    fake(monkeypatch, pre=image(-25))
    r = pipeline.run_pass(AREA, SCENE, tmp_path, onnx_model(tmp_path, [0, 0, 0, -1]))
    assert (r.status, r.reasons, r.rule_iou) == ("ok", (), 0.0)
