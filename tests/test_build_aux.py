import tomllib

import build_aux

from floodlens import context


def test_record_keeps_other_entries_and_replaces_its_own(monkeypatch, tmp_path):
    config = tmp_path / "prebuilt.toml"
    monkeypatch.setattr(context, "CONFIG", config)
    build_aux.record("hue", 2026, "a" * 64)
    build_aux.record("le-thuy", 2027, "b" * 64)
    build_aux.record("hue", 2026, "c" * 64)
    got = tomllib.loads(config.read_text("utf-8"))
    assert {a: {y: e["sha256"][0] for y, e in v.items()} for a, v in got.items()} == {
        "hue": {"2026": "c"},
        "le-thuy": {"2027": "b"},
    }
    assert got["hue"]["2026"]["url"].endswith("/releases/download/aux-hue/aux-hue-2026.npz")
