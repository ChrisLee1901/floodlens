"""The live model: models/production.json and the file it points to."""

import hashlib
import json
import urllib.request
from pathlib import Path

from floodlens import sentinel

PRODUCTION = Path("models/production.json")
CACHE = sentinel.CACHE / "models"


class ModelMissing(Exception):
    """An onnx model whose file cannot be had with the right SHA-256."""


def load(path: Path = PRODUCTION) -> dict:
    return json.loads(path.read_text("utf-8"))


def fetch(spec: dict) -> Path | None:
    """The verified local model file, downloaded if needed; None for a rule."""
    if spec["kind"] == "rule":
        return None
    if spec["kind"] != "onnx":
        raise ValueError(f"unknown model kind: {spec['kind']}")
    url, sha256 = spec["url"], spec["sha256"]
    if not url or not sha256:
        raise ModelMissing(f"model_missing: {spec['name']} has no url or sha256")
    path = CACHE / f"{sha256}.onnx"
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == sha256:
        return path

    def download():
        with urllib.request.urlopen(url, timeout=120) as r:
            return r.read()

    try:
        data = sentinel._retry(download)
    except sentinel.ReadFailed as e:
        raise ModelMissing(f"model_missing: download of {url} failed: {e}") from e
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ModelMissing(f"model_missing: wrong SHA-256 for {url}")
    path.parent.mkdir(parents=True, exist_ok=True)
    sentinel._write_cache(path, lambda f: f.write(data))
    return path
