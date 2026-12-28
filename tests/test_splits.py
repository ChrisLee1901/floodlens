import sys
from pathlib import Path

import pandas as pd
import pytest
from shapely.geometry import box

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import make_splits as ms  # noqa: E402

VN = {"EMSR848", "EMSR754", "EMSR399", "EMSR450", "EMSR844"}
TEST_AOIS = {"5", "6", "11", "12", "13", "15"}


def row(event, tile, x, *, y=50.0, bbox="0", invalid=0.0, time="2020-01-01", pos=0.0):
    return {
        "event_id": event,
        "tile_id": tile,
        "bbox_id": bbox,
        "invalid_pixel_frac": invalid,
        "event_time": pd.Timestamp(time),
        "geometry": box(x, y, x + 1, y + 1),
        "positive_proportion": pos,
    }


def synthetic():
    rows = [
        # vn_test: two rows on the same cell, the lower invalid fraction wins
        row("EMSR848", "5", 107, y=16, invalid=0.5, time="2025-10-27"),
        row("EMSR848", "11", 107, y=16, invalid=0.1, time="2025-10-27"),
        # equal fraction: the smaller tile_id wins numerically (6 before 13)
        row("EMSR848", "13", 109, y=16, time="2025-10-27"),
        row("EMSR848", "6", 109, y=16, time="2025-10-27"),
        row("EMSR848", "1", 107, y=16, time="2025-10-27"),  # agree, on top of test
        row("EMSR848", "1", 111, y=16, bbox="1", time="2025-10-27"),  # agree
        row("EMSR754", "1", 105, y=21, time="2024-09-09"),
        row("EMSR399", "1", 105, y=10, time="2019-10-27"),
        row("NEAR", "1", 103, y=18, time="2024-09-20"),  # near Vietnam, within 30 days
        row("NEARLATE", "1", 103, y=19, time="2022-01-01"),
    ]
    # Two activations sharing a tile must land on the same side of train/val.
    rows += [row("PAIRA", "1", 0), row("PAIRB", "1", 0.5)]
    for k in range(20):
        rows += [row(f"E{k}", str(t), t, y=2 * k - 60, pos=t / 100) for t in range(70)]
    return pd.DataFrame(rows)


def split_of(out, event):
    return set(out.loc[out.event_id == event, "split"])


def test_vietnam_rules_on_synthetic():
    out = ms.make_splits(synthetic(), n_train=100).set_index("tile")
    assert out.loc["EMSR848-11-0", "split"] == "vn_test"
    assert out.loc["EMSR848-5-0", "reason"] == "vn_test_duplicate"
    assert out.loc["EMSR848-6-0", "split"] == "vn_test"
    assert out.loc["EMSR848-13-0", "reason"] == "vn_test_duplicate"
    assert out.loc["EMSR848-1-0", "reason"] == "overlaps_vn_test"
    assert out.loc["EMSR848-1-1", "split"] == "vn_agree"
    assert out.loc["EMSR754-1-0", "split"] == "vn_dev"
    assert out.loc["EMSR399-1-0", "reason"] == "vn_other_event"
    assert out.loc["NEAR-1-0", "reason"] == "near_vietnam"
    assert out.loc["NEARLATE-1-0", "split"] in {"train", "val"}


def test_train_val_rules_on_synthetic():
    out = ms.make_splits(synthetic(), n_train=100)
    assert split_of(out, "PAIRA") == split_of(out, "PAIRB")
    train, val = out[out.split == "train"], out[out.split == "val"]
    assert len(train) == 100
    assert not set(train.event_id) & set(val.event_id)
    assert not set(out[out.split.isin(["train", "val"])].event_id) & VN
    # 12% of 23 candidate activations, and at most 60 tiles each
    assert val.event_id.nunique() >= 0.12 * 23
    assert val.groupby("event_id").size().max() <= 60
    # round robin: activations contribute evenly
    n = train.groupby("event_id").size().drop(["PAIRA", "PAIRB", "NEARLATE"], errors="ignore")
    assert n.max() - n.min() <= 1


def test_interleave_takes_wettest_and_driest():
    cat = pd.DataFrame([row("A", str(t), 3 * t, pos=t / 10) for t in range(5)])
    assert [c.split("-")[1] for c in ms.ranked(cat.assign(tile=ms.codes(cat)))] == list("40312")


def test_rerun_is_byte_identical():
    a = ms.to_csv(ms.make_splits(synthetic(), n_train=100))
    b = ms.to_csv(ms.make_splits(synthetic().sample(frac=1, random_state=1), n_train=100))
    assert a == b and b"\r" not in a


# --- the committed file, no downloads needed ---


@pytest.fixture(scope="module")
def committed():
    return pd.read_csv(ROOT / "data" / "splits.csv", keep_default_na=False)


def test_committed_vietnam_counts(committed):
    split, reason = committed.split.value_counts(), committed.reason.value_counts()
    assert split["vn_test"] == 25
    assert split["vn_test"] + reason["vn_test_duplicate"] == 33
    assert split["vn_agree"] + reason["overlaps_vn_test"] == 280
    assert split["vn_dev"] == 51
    assert reason["vn_other_event"] == 19
    assert split["dropped"] >= 19
    t = committed[committed.split == "vn_test"]
    assert set(t.event_id) == {"EMSR848"}
    assert set(t.tile.str.split("-").str[1]) <= TEST_AOIS
    a = committed[committed.split == "vn_agree"]
    assert not set(a.tile.str.split("-").str[1]) & TEST_AOIS


def test_committed_no_leak(committed):
    assert committed.tile.is_unique
    train, val = committed[committed.split == "train"], committed[committed.split == "val"]
    assert len(train) == 3000
    assert not set(train.event_id) & set(val.event_id)
    assert not set(committed[committed.split.isin(["train", "val"])].event_id) & VN
    assert val.groupby("event_id").size().max() <= 60
    # bounds are lon/lat boxes around slightly rotated tiles, so allow edge slivers
    for other in (val, committed[committed.split.isin(["vn_test", "vn_dev", "vn_agree"])]):
        for r in other.itertuples():
            w = train[["maxx"]].clip(upper=r.maxx).maxx - train.minx.clip(lower=r.minx)
            h = train[["maxy"]].clip(upper=r.maxy).maxy - train.miny.clip(lower=r.miny)
            share = w.clip(lower=0) * h.clip(lower=0) / ((r.maxx - r.minx) * (r.maxy - r.miny))
            assert share.max() < 0.1, r.tile


def test_committed_lf():
    assert b"\r" not in (ROOT / "data" / "splits.csv").read_bytes()


# --- the real catalog, only when downloaded ---


@pytest.mark.skipif(
    not all((ms.CACHE / f).exists() for f in ms.SHA256), reason="GEOID-Flood files not downloaded"
)
def test_real_catalog_reproduces_committed_file():
    cat = ms.load()
    out = ms.make_splits(cat)
    assert ms.to_csv(out) == (ROOT / "data" / "splits.csv").read_bytes()
    # exact polygons: train touches neither val nor any Vietnam tile
    geom = dict(zip(ms.codes(cat), cat.geometry, strict=True))
    held = out[out.split.isin(["val", "vn_test", "vn_dev", "vn_agree"])].tile
    train = out[out.split == "train"].tile
    assert not ms.overlaps([geom[t] for t in train], [geom[t] for t in held])
