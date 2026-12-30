import hashlib
import json
from dataclasses import replace
from datetime import UTC, date, datetime

import numpy as np
import pytest
import rasterio

from floodlens import cli, context, pipeline, sentinel
from floodlens.context import Context
from floodlens.types import Area, Scene

AREA = Area("t", "t", "t", (105.0, 16.0, 105.003, 16.003), 32648)
SHAPE = sentinel.grid(AREA)[1]
SCENE = Scene("t_post", "t", datetime(2025, 11, 7, 22, tzinfo=UTC), "s1a", 18, ("post",))
BEFORE = Scene("t_pre", "t", datetime(2025, 10, 14, 22, tzinfo=UTC), "s1a", 18, ("pre",))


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
    r = pipeline.run_pass(AREA, SCENE, tmp_path)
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
    r = pipeline.run_pass(AREA, SCENE, tmp_path)
    assert (r.status, r.reasons, r.reference_id) == ("no_data", ("no_reference",), None)
    no_map(r, tmp_path)


@pytest.mark.parametrize("images", [{"post": image(-25, cover=0)}, {"pre": image(-12, cover=0)}])
def test_no_common_pixel_is_no_data_not_no_reference(monkeypatch, tmp_path, images):
    # pick_reference also gives None for a pass without imagery: that must not be the reason
    fake(monkeypatch, reference=None if "post" in images else BEFORE, **images)
    r = pipeline.run_pass(AREA, SCENE, tmp_path)
    assert (r.status, r.reasons, r.valid_fraction) == ("no_data", ("low_coverage",), 0.0)
    no_map(r, tmp_path)


def test_coverage_under_60_percent_is_low_confidence(monkeypatch, tmp_path):
    fake(monkeypatch, post=image(-25, cover=0.5))
    r = pipeline.run_pass(AREA, SCENE, tmp_path)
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
    r = pipeline.run_pass(AREA, SCENE, tmp_path)
    assert (r.status, r.reasons) == ("no_data", (reason,))
    no_map(r, tmp_path)


def test_a_rerun_that_fails_removes_the_old_mask(monkeypatch, tmp_path):
    fake(monkeypatch)
    pipeline.run_pass(AREA, SCENE, tmp_path)
    fake(monkeypatch, reference=None)
    pipeline.run_pass(AREA, SCENE, tmp_path)
    assert not (tmp_path / "t_post" / "mask.tif").exists()


def test_cli_runs_every_pass_of_the_window(monkeypatch, tmp_path, capsys):
    asked, ran = [], []

    def find(area, start, end):
        asked.append((area.id, start, end))
        return [SCENE]

    monkeypatch.setattr(sentinel, "load_areas", lambda: {"t": AREA})
    monkeypatch.setattr(sentinel, "find_scenes", find)
    fake_result = pipeline._no_data(SCENE, "read_failed")
    monkeypatch.setattr(pipeline, "run_pass", lambda a, s, out: ran.append(out) or fake_result)
    args = ["run", "--area", "t", "--since", "2025-11-07", "--until", "2025-11-08"]
    cli.main([*args, "--out", str(tmp_path)])
    assert asked == [("t", date(2025, 11, 7), date(2025, 11, 8))] and ran == [tmp_path]
    assert "no_data" in capsys.readouterr().out


def test_cli_says_when_there_is_no_pass(monkeypatch, capsys):
    monkeypatch.setattr(sentinel, "load_areas", lambda: {"t": AREA})
    monkeypatch.setattr(sentinel, "find_scenes", lambda *a: [])
    cli.main(["run", "--area", "t", "--since", "2025-11-07"])
    assert "no pass" in capsys.readouterr().out


def test_an_unexpected_error_leaves_no_old_result(monkeypatch, tmp_path):
    fake(monkeypatch)
    pipeline.run_pass(AREA, SCENE, tmp_path)

    def boom(*a):
        raise OSError("disk full")

    monkeypatch.setattr(pipeline, "_write_mask", boom)
    with pytest.raises(OSError):
        pipeline.run_pass(AREA, SCENE, tmp_path)
    assert list((tmp_path / "t_post").iterdir()) == []


@pytest.mark.parametrize("day, year", [(date(2026, 11, 30), 2026), (date(2026, 12, 25), 2027)])
def test_december_uses_the_season_it_belongs_to(monkeypatch, tmp_path, day, year):
    fake(monkeypatch)
    ctx, asked = context.load(AREA, 2026), []
    monkeypatch.setattr(context, "load", lambda area, y: asked.append(y) or ctx)
    acquired = datetime(day.year, day.month, day.day, tzinfo=UTC)
    dark = {"t_post": -25, "t_pre": -12}
    monkeypatch.setattr(sentinel, "read_scene", lambda s, a: image(dark[s.id]))
    pipeline.run_pass(AREA, replace(SCENE, acquired=acquired), tmp_path)
    assert asked == [year]


def test_cli_goes_on_after_a_broken_pass_and_exits_non_zero(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(sentinel, "load_areas", lambda: {"t": AREA})
    monkeypatch.setattr(sentinel, "find_scenes", lambda *a: [BEFORE, SCENE])

    def run(area, scene, out):
        if scene is BEFORE:
            raise OSError("disk full")
        return pipeline._no_data(scene, "no_reference")

    monkeypatch.setattr(pipeline, "run_pass", run)
    with pytest.raises(SystemExit) as stop:
        cli.main(["run", "--area", "t", "--since", "2025-10-01", "--out", str(tmp_path)])
    printed = capsys.readouterr().out
    assert stop.value.code == 1 and "disk full" in printed and "no_reference" in printed
