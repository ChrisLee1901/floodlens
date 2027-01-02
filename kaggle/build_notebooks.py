"""Write kaggle/<name>.ipynb from kaggle/src/<name>.py: python kaggle/build_notebooks.py

Do not edit the notebooks by hand, CI compares them. scripts/kaggle_run.py fills in COMMIT.
"""

import json
from pathlib import Path

HERE = Path(__file__).parent
REPO = "https://github.com/ChrisLee1901/floodlens"
TITLES = {
    "data": "floodlens: build the training tiles (CPU)",
    "train": "floodlens: train the flood segmentation model (GPU)",
    "evaluate": "floodlens: export to ONNX and score on Vietnam 2024 (CPU)",
    "sweep": "floodlens: train and compare the ideas of Phase 2B (GPU)",
    "diagnose": "floodlens: where the model loses points (CPU)",
    "data_aux": "floodlens: extra input layers (CPU)",
    "probe": "floodlens: false alarms on dry-season cropland (CPU)",
    "int8_gap": "floodlens: what INT8 costs the A1 screening run (CPU)",
    "infer_v2": "floodlens: INT8 of the v2 candidate, windows and probabilities (CPU)",
    "tune": "floodlens: temperature, threshold and post-processing of v2 (CPU)",
    "evaluate_v2": "floodlens: score v2 beside v1 on Vietnam 2024, once (CPU)",
}
COMMIT_LINE = "COMMIT = "
SETUP = f"""\
import os
import subprocess
import sys

assert COMMIT, "push this notebook with scripts/kaggle_run.py"
assert sys.version_info >= (3, 12), sys.version
HOME = "/tmp/floodlens"
subprocess.run(["git", "clone", "-q", "{REPO}", HOME], check=True)
subprocess.run(["git", "checkout", "-q", COMMIT], cwd=HOME, check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", HOME + "[train]", "uv"], check=True)
os.chdir(HOME)
os.environ["FLOODLENS_COMMIT"] = COMMIT
sys.path[:0] = [HOME + "/kaggle/src", HOME + "/scripts"]
"""
CREDITS = (
    "Contains modified Copernicus Sentinel data. Labels: GEOID-Flood (CC BY 4.0), from Copernicus "
    "EMS © European Union. Dry-season labels: JRC Global Surface Water (EC JRC/Google) and "
    "Copernicus Emergency Management Service Global Flood Monitoring. Land cover: ESA WorldCover "
    "(CC BY 4.0). Elevation: Copernicus DEM."
)


def build(name: str) -> str:
    intro = f"# {TITLES[name]}\n\nGenerated from [kaggle/src/{name}.py]({REPO}). {CREDITS}"
    sources = [
        ("markdown", intro),
        ("code", f'{COMMIT_LINE}""'),
        ("code", SETUP),
        ("code", (HERE / "src" / f"{name}.py").read_text("utf-8")),
    ]
    cells = []
    for i, (kind, source) in enumerate(sources):
        cell = {"cell_type": kind, "id": f"{name}-{i}", "metadata": {}, "source": source}
        if kind == "code":
            cell |= {"execution_count": None, "outputs": []}
        cells.append(cell)
    kernel = {"display_name": "Python 3", "language": "python", "name": "python3"}
    book = {"cells": cells, "metadata": {"kernelspec": kernel}, "nbformat": 4, "nbformat_minor": 5}
    return json.dumps(book, ensure_ascii=False, indent=1) + "\n"


if __name__ == "__main__":
    for name in TITLES:
        (HERE / f"{name}.ipynb").write_text(build(name), "utf-8", newline="\n")
