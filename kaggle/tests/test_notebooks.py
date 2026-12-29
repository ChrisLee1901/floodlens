import json
import re
from pathlib import Path

import build_notebooks
import pytest

FOLDER = Path("kaggle")


@pytest.mark.parametrize("name", list(build_notebooks.TITLES))
def test_notebook_is_generated_from_its_source(name):
    book = build_notebooks.build(name)
    assert (FOLDER / f"{name}.ipynb").read_text("utf-8") == book, "run build_notebooks.py"
    cells = json.loads(book)["cells"]
    assert cells[-1]["source"] == (FOLDER / "src" / f"{name}.py").read_text("utf-8")
    assert sum(c["source"].startswith(build_notebooks.COMMIT_LINE) for c in cells) == 1
    for cell in cells:
        if cell["cell_type"] == "code":
            compile(cell["source"], name, "exec")


@pytest.mark.parametrize("path", sorted(FOLDER.rglob("*.ipynb")) + sorted(FOLDER.glob("src/*.py")))
def test_no_secret_or_personal_data(path):
    text = path.read_text("utf-8")
    if path.suffix == ".ipynb":
        text = "\n".join(c["source"] for c in json.loads(text)["cells"])
    secret = r"hf_[A-Za-z0-9]{20}|gh[pousr]_\w{20}|KGAT_|api_key|password|secret"
    assert not re.search(secret, text, re.I)
    assert not re.search(r"[\w.+-]+@[\w-]+\.\w+", text)  # e-mail addresses
    assert not re.search(r"[A-Z]:[\\/]Users|/home/|kaggle\.json", text)


def test_only_data_py_opens_tile_files_and_nothing_names_vn_test():
    for path in FOLDER.glob("src/*.py"):
        code = "\n".join(line.split("#")[0] for line in path.read_text("utf-8").splitlines())
        code = re.sub(r'"""(?:.|\n)*?"""', "", code)
        assert "vn_test" not in code and "EMSR848" not in code, path
        if path.name != "data.py":
            assert "splits.csv" not in code and "np.load" not in code and ".npz" not in code, path
