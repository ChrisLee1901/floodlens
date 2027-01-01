import sys
from pathlib import Path

import pandas as pd
import pytest
from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import make_splits as ms

ROOT = ms.ROOT

VN = {"EMSR848", "EMSR754", "EMSR399", "EMSR450", "EMSR844"}
TEST_AOIS = {"5", "6", "11", "12", "13", "15"}


def row(event, tile, x, *, y=50.0, bbox="0", invalid=0.0, time="2020-01-01", pos=0.0, valid=1.0):
    return {
        "event_id": event,
        "tile_id": tile,
        "bbox_id": bbox,
        "invalid_pixel_frac": invalid,
        "event_time": pd.Timestamp(time),
        "geometry": box(x, y, x + 1, y + 1),
        "positive_proportion": pos,
        "valid_fraction": valid,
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
        # tiles 0-4 of each have almost no usable label, tile 5 sits on the limit
        for t in range(70):
            valid = 0.05 if t < 5 else 0.10 if t == 5 else 1.0
            rows.append(row(f"E{k}", str(t), t, y=2 * k - 60, pos=t / 100, valid=valid))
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


def assert_rank_balanced(out):
    for name in ("train", "val"):
        part = out[out.split == name].assign(rank=lambda d: d["rank"].astype(int))
        assert sorted(part["rank"]) == list(range(len(part)))
        total = part.event_id.value_counts()
        for n in (len(total) // 2, len(total), 3 * len(total) + 7, len(part) // 2):
            got = part[part["rank"] < n].event_id.value_counts().reindex(total.index, fill_value=0)
            # an activation may only lag behind if it has run out of tiles
            assert ((got >= got.max() - 1) | (got == total)).all(), (name, n)


def test_low_valid_label_leaves_train_only():
    cat = synthetic()
    out = ms.make_splits(cat, n_train=100)
    everything = ms.make_splits(cat.assign(valid_fraction=1.0), n_train=100)
    low = set(ms.codes(cat)[cat.valid_fraction < 0.10])
    dropped = out[out.reason == "low_valid_label"]
    assert set(dropped.split) == {"dropped"} and set(dropped.tile) <= low
    assert not low & set(out[out.split == "train"].tile)
    assert set(dropped.event_id) == {f"E{k}" for k in range(20)} - set(
        out[out.split == "val"].event_id
    )

    def others(d):
        return d[~d.split.isin(["train", "dropped"])].reset_index(drop=True)

    pd.testing.assert_frame_equal(others(out), others(everything))
    assert_rank_balanced(out)
    assert out[~out.split.isin(["train", "val"])]["rank"].isna().all()


def test_interleave_takes_wettest_and_driest():
    cat = pd.DataFrame([row("A", str(t), 3 * t, pos=t / 10) for t in range(5)])
    assert [c.split("-")[1] for c in ms.ranked(cat.assign(tile=ms.codes(cat)))] == list("40312")


def test_rerun_is_byte_identical():
    a = ms.to_csv(ms.make_splits(synthetic(), n_train=100))
    b = ms.to_csv(ms.make_splits(synthetic().sample(frac=1, random_state=1), n_train=100))
    assert a == b and b"\r" not in a


def test_extra_goes_on_where_train_stopped_up_to_a_higher_cap():
    cat = synthetic()
    out = ms.make_splits(cat, n_train=1000)
    extra = ms.make_extra(cat, out, n=80)
    train, val = out[out.split == "train"], out[out.split == "val"]
    assert set(extra.split) == {"train_extra"} and len(extra) == 80
    assert sorted(extra["rank"]) == list(range(1000, 1080))
    assert not set(extra.tile) & set(out.tile)
    assert not set(extra.event_id) & (set(val.event_id) | VN)
    assert set(extra.event_id) <= set(train.event_id)
    n = pd.concat([train, extra]).groupby("event_id").size()
    assert ms.MAX_PER_EVENT < n.max() <= ms.MAX_EXTRA
    low = set(ms.codes(cat)[cat.valid_fraction < 0.10])
    assert not low & set(extra.tile)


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


@pytest.fixture(scope="module")
def extra():
    return pd.read_csv(ROOT / "data" / "splits_extra.csv", keep_default_na=False)


def test_committed_extra_follows_the_rules_of_train(committed, extra):
    train = committed[committed.split == "train"]
    assert list(extra.columns) == ms.OUT and set(extra.split) == {"train_extra"}
    assert len(extra) == 3000 and sorted(extra["rank"]) == list(range(3000, 6000))
    assert not set(extra.tile) & set(committed.tile)
    assert set(extra.event_id) <= set(train.event_id)
    assert pd.concat([train, extra]).groupby("event_id").size().max() <= ms.MAX_EXTRA
    assert b"\r" not in (ROOT / "data" / "splits_extra.csv").read_bytes()


def test_committed_no_leak(committed, extra):
    assert committed.tile.is_unique
    train, val = committed[committed.split == "train"], committed[committed.split == "val"]
    assert len(train) == 3000
    train = pd.concat([train, extra])
    assert not set(train.event_id) & set(val.event_id)
    assert not set(committed[committed.split.isin(["train", "val"])].event_id) & VN
    assert val.groupby("event_id").size().max() <= 60
    # bounds are lon/lat boxes around slightly rotated tiles, so allow edge slivers
    vn = committed[committed.split.isin(["vn_test", "vn_dev", "vn_agree"])]
    for left, other in ((train, val), (train, vn), (val, vn)):  # train: the extra tiles too
        for r in other.itertuples():
            w = left[["maxx"]].clip(upper=r.maxx).maxx - left.minx.clip(lower=r.minx)
            h = left[["maxy"]].clip(upper=r.maxy).maxy - left.miny.clip(lower=r.miny)
            share = w.clip(lower=0) * h.clip(lower=0) / ((r.maxx - r.minx) * (r.maxy - r.miny))
            assert share.max() < 0.1, r.tile


def test_committed_rank(committed):
    assert_rank_balanced(committed)
    assert set(committed[~committed.split.isin(["train", "val"])]["rank"]) == {""}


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
    extra = ms.make_extra(cat, out)
    assert ms.to_csv(extra) == (ROOT / "data" / "splits_extra.csv").read_bytes()
    # exact polygons: train touches neither val nor any Vietnam tile
    geom = dict(zip(ms.codes(cat), cat.geometry, strict=True))

    def polys(*names):
        return [geom[t] for t in out[out.split.isin(names)].tile]

    vn = polys("vn_test", "vn_dev", "vn_agree")
    trained = polys("train") + [geom[t] for t in extra.tile]
    assert not ms.overlaps(trained, polys("val") + vn)
    assert not ms.overlaps(polys("val"), vn)
