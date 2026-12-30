import hashlib
import json

import pytest

from floodlens import production, sentinel

DATA = b"onnx bytes"
SHA = hashlib.sha256(DATA).hexdigest()


@pytest.fixture(autouse=True)
def cache(monkeypatch, tmp_path):
    monkeypatch.setattr(production, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(sentinel.time, "sleep", lambda _: None)
    return tmp_path / "cache"


def onnx(tmp_path, sha=SHA):
    release = tmp_path / "model.onnx"
    release.write_bytes(DATA)
    return {"name": "m", "kind": "onnx", "url": release.as_uri(), "sha256": sha}, release


def test_load_reads_the_json(tmp_path):
    spec, _ = onnx(tmp_path)
    path = tmp_path / "production.json"
    path.write_text(json.dumps(spec), "utf-8")
    assert production.load(path) == spec


def test_downloads_once_and_repairs_a_damaged_copy(tmp_path):
    spec, release = onnx(tmp_path)
    path = production.fetch(spec)
    assert path is not None and path.read_bytes() == DATA
    path.write_bytes(b"truncated")
    assert production.fetch(spec) == path and path.read_bytes() == DATA
    release.unlink()
    assert production.fetch(spec) == path


def test_refuses_a_wrong_sha256(tmp_path, cache):
    spec, _ = onnx(tmp_path, sha="0" * 64)
    with pytest.raises(production.ModelMissing, match="SHA-256"):
        production.fetch(spec)
    assert not list(cache.glob("*"))


def test_reports_a_failed_download_and_null_url(tmp_path):
    spec, release = onnx(tmp_path)
    release.unlink()
    with pytest.raises(production.ModelMissing, match="download"):
        production.fetch(spec)
    with pytest.raises(production.ModelMissing):
        production.fetch(spec | {"url": None, "sha256": None})


def test_a_rule_needs_no_file():
    spec = {"name": "change-rule-v1", "kind": "rule", "url": None, "sha256": None}
    assert production.fetch(spec) is None


def test_an_unknown_kind_is_an_error():
    with pytest.raises(ValueError, match="kind"):
        production.fetch({"kind": "torch"})
