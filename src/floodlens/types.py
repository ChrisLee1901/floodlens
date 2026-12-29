"""Shared data types (docs/superpowers/plans/phases/00-shared.md)."""

from dataclasses import dataclass
from datetime import datetime
from typing import Literal

Status = Literal["ok", "low_confidence", "no_data"]
# 3 (seasonal) is only produced by postprocessing
CLASSES = {"background": 0, "permanent": 1, "flood": 2, "seasonal": 3, "nodata": 255}


@dataclass(frozen=True)
class Area:
    id: str
    name_vi: str
    name_en: str
    bbox: tuple[float, float, float, float]  # EPSG:4326
    epsg: int  # the area's 10 m UTM grid


@dataclass(frozen=True)
class Scene:
    """One pass, with the slices of the same orbit merged."""

    id: str  # "<area>_<YYYYMMDDTHHMM>_<relorbit>"
    area: str
    acquired: datetime  # UTC, with tzinfo
    platform: str
    relative_orbit: int
    items: tuple[str, ...]  # STAC ids


@dataclass(frozen=True)
class PassResult:
    scene_id: str
    reference_id: str | None
    status: Status
    reasons: tuple[str, ...]
    model: str  # e.g. "unet-r18-v1" or "change-rule-v1"
    flood_km2: float | None
    seasonal_km2: float | None
    permanent_km2: float | None
    valid_fraction: float
    rule_iou: float | None  # agreement between the model and change_rule
    files: dict[str, str]  # name -> SHA-256
