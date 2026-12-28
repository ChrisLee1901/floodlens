import dataclasses

import pytest

from floodlens import cli
from floodlens.types import CLASSES, Area


def test_classes_are_fixed():
    assert CLASSES == {"background": 0, "permanent": 1, "flood": 2, "seasonal": 3, "nodata": 255}


def test_data_types_are_frozen():
    area = Area("hue", "Huế", "Hue", (107.4, 16.3, 107.8, 16.6), 32648)
    with pytest.raises(dataclasses.FrozenInstanceError):
        area.id = "x"  # pyright: ignore[reportAttributeAccessIssue]


def test_cli_help(capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["--help"])
    assert e.value.code == 0 and "floodlens" in capsys.readouterr().out
