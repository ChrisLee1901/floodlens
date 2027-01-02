import hashlib
import tomllib
from datetime import UTC, date, datetime, timedelta

import build_aux
import numpy as np
import pytest

from floodlens import aux_layers, context, sentinel
from floodlens.types import Scene


def test_record_keeps_other_entries_and_replaces_its_own(monkeypatch, tmp_path):
    config = tmp_path / "prebuilt.toml"
    monkeypatch.setattr(context, "CONFIG", config)
    build_aux.record("hue", "2026", "a" * 64)
    build_aux.record("le-thuy", "2027", "b" * 64)
    build_aux.record("hue", "2026", "c" * 64)
    got = tomllib.loads(config.read_text("utf-8"))
    assert {a: {y: e["sha256"][0] for y, e in v.items()} for a, v in got.items()} == {
        "hue": {"2026": "c"},
        "le-thuy": {"2027": "b"},
    }
    assert got["hue"]["2026"]["url"].endswith("/releases/download/aux-hue/aux-hue-2026.npz")


def test_statistics_are_built_for_every_orbit_with_enough_passes(monkeypatch, tmp_path):
    before = date(2026, 12, 1)
    monkeypatch.setattr(context, "CONFIG", tmp_path / "prebuilt.toml")
    monkeypatch.setattr(context, "AUX", tmp_path)

    def find(area, start, end):
        passes = [(18, d) for d in (20, 40, 60, 80)] + [(55, d) for d in (20, 40, 60)]
        when = datetime(2026, 12, 1, tzinfo=UTC)
        return [
            Scene(f"{o}_{d}", area.id, when - timedelta(days=d), "s1a", o, (f"{o}_{d}",))
            for o, d in passes
        ]

    monkeypatch.setattr(sentinel, "find_scenes", find)
    monkeypatch.setattr(sentinel, "_hrefs", lambda ids: [{} for _ in ids])
    monkeypatch.setattr(sentinel, "read_scene", lambda s, a, h: np.full((2, 3, 3), 0.1, "float32"))
    aux_layers.reference_passes.cache_clear()
    build_aux.build_stats(sentinel.load_areas()["hue"], before)
    path = tmp_path / "aux-hue-stats-18-2026-12.npz"  # orbit 55 stays missing
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    url = build_aux.URL.format(area="hue", key="stats-18-2026-12")
    assert url.endswith(f"/aux-hue/{path.name}")
    assert tomllib.loads(context.CONFIG.read_text("utf-8")) == {
        "hue": {"stats-18-2026-12": {"url": url, "sha256": sha}}
    }


def test_a_month_whose_window_is_still_open_is_refused(monkeypatch):
    def search(*a):
        raise LookupError("searched")

    monkeypatch.setattr(sentinel, "find_scenes", search)
    area, today = sentinel.load_areas()["hue"], datetime.now(UTC).date()
    for days in (12, 40):  # the last day of the window is today, or to come
        with pytest.raises(SystemExit, match="not over"):
            build_aux.build_stats(area, today + timedelta(days=days))
    with pytest.raises(LookupError):
        build_aux.build_stats(area, today + timedelta(days=11))


def test_merge_takes_the_entries_of_the_build_jobs_and_keeps_the_known_ones(monkeypatch, tmp_path):
    jobs = []
    for name, key in (("a", "stats-18-2026-12"), ("b", "stats-55-2026-12")):
        jobs.append(tmp_path / f"{name}.toml")
        monkeypatch.setattr(context, "CONFIG", jobs[-1])
        build_aux.record("hue", "2026", "0" * 64)
        build_aux.record("hue", key, name * 64)
    monkeypatch.setattr(context, "CONFIG", tmp_path / "prebuilt.toml")
    build_aux.record("hue", "2026", "1" * 64)
    build_aux.merge(jobs)
    got = tomllib.loads(context.CONFIG.read_text("utf-8"))["hue"]
    assert {k: e["sha256"][0] for k, e in got.items()} == {
        "2026": "1",
        "stats-18-2026-12": "a",
        "stats-55-2026-12": "b",
    }
