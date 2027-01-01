"""Lock the dataset splits, and the extra tiles of E1. Rules: 00-shared.md of the plan (phases/).

Run:  uv run --no-project --with pandas --with pyarrow --with shapely python scripts/make_splits.py
"""

import hashlib
import math
from itertools import zip_longest
from pathlib import Path

import numpy as np
import pandas as pd
import shapely

ROOT = Path(__file__).parents[1]
CACHE = ROOT / "runs" / "cache"
SHA256 = {  # GEOID-Flood v1.1, main tree
    "tile_catalog.parquet": "8599287a1a8cffc73014938a72698acd360414e47fbc54cdaa953b4ce3ab0e6d",
    "data_tiles_s256_st128.csv": "9c29ff58f56ec9a79fbb666815d19801d125ce2ff1f53e401c68925fa36ebd7d",
}
VN_EVENTS = {"EMSR848", "EMSR754", "EMSR399", "EMSR450", "EMSR844"}
TEST_AOIS = {"5", "6", "11", "12", "13", "15"}
# shortcut: lon/lat box around Vietnam grown by 200 km, a superset of the true buffer (it may drop
# too much, never too little). No activation in v1.1 falls in it; use a real border if one does.
NEAR_VN = shapely.box(100.1, 6.3, 111.5, 25.2)
MAX_PER_EVENT = 60
MAX_EXTRA = 120  # of `train` and its extra tiles together
VAL_SHARE = 0.12
MIN_VALID = 0.10  # train only, see docs/adr/0002-loc-nhan-train.md
OUT = ["tile", "event_id", "split", "reason", "rank", "minx", "miny", "maxx", "maxy"]


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def codes(cat):
    return cat.event_id + "-" + cat.tile_id + "-" + cat.bbox_id


def overlaps(a, b):
    """Index pairs (i, j) where a[i] and b[j] share area. Touching edges do not count."""
    a, b = np.asarray(a, dtype=object), np.asarray(b, dtype=object)  # lists must take index arrays
    i, j = shapely.STRtree(b).query(a, predicate="intersects")
    share = shapely.area(shapely.intersection(a[i], b[j]))
    keep = share > 1e-9 * shapely.area(a[i])  # above floating-point noise
    return list(zip(i[keep].tolist(), j[keep].tolist(), strict=True))


def ranked(tiles):
    """One activation's tiles: wettest, driest, 2nd wettest, 2nd driest, ..."""
    order = tiles.sort_values(
        ["positive_proportion", "tile"], ascending=[False, True]
    ).tile.tolist()
    half = (len(order) + 1) // 2
    pairs = zip_longest(order[:half], order[half:][::-1])
    return [t for pair in pairs for t in pair if t is not None]


def round_robin(queues, events):
    """One tile per activation per turn, activations in hash order."""
    turns = zip_longest(*[queues.get(e, []) for e in sorted(events, key=sha)])
    return [t for turn in turns for t in turn if t is not None]


def make_splits(cat, n_train=3000, cap=MAX_PER_EVENT):
    cat = cat.assign(tile=codes(cat)).sort_values("tile").reset_index(drop=True)
    assert cat.tile.is_unique
    split, reason = {}, {}

    def put(tiles, name, why=""):
        for t in tiles:
            split[t], reason[t] = name, why

    # vn_test: one tile per cell, the fewest invalid pixels then the smallest tile_id
    vn848 = cat[cat.event_id == "EMSR848"]
    test = vn848[vn848.tile_id.isin(TEST_AOIS)]
    test = test.assign(a=test.tile_id.astype(int), b=test.bbox_id.astype(int))
    test = test.sort_values(["invalid_pixel_frac", "a", "b"])
    clash = overlaps(test.geometry.values, test.geometry.values)
    kept = []
    for i in range(len(test)):
        if not any((i, k) in clash for k in kept):
            kept.append(i)
    put(test.tile, "dropped", "vn_test_duplicate")
    put(test.tile.iloc[kept], "vn_test")

    agree = vn848[~vn848.tile_id.isin(TEST_AOIS)]
    on_test = {i for i, _ in overlaps(agree.geometry.values, test.geometry.values)}
    put(agree.tile, "vn_agree")
    put(agree.tile.iloc[sorted(on_test)], "dropped", "overlaps_vn_test")

    put(cat[cat.event_id == "EMSR754"].tile, "vn_dev")
    put(
        cat[cat.event_id.isin(VN_EVENTS - {"EMSR848", "EMSR754"})].tile, "dropped", "vn_other_event"
    )

    rest = cat[~cat.event_id.isin(VN_EVENTS)]
    when = pd.to_datetime(cat.event_time)
    vn_times = when[cat.event_id.isin({"EMSR848", "EMSR754"})].unique()
    in_time = pd.Series(False, index=cat.index)
    for t in vn_times:
        in_time |= (when - t).abs() <= pd.Timedelta(days=30)
    near = rest[shapely.intersects(rest.geometry.values, NEAR_VN) & in_time[rest.index]]
    put(cat[cat.event_id.isin(set(near.event_id))].tile, "dropped", "near_vietnam")
    rest = rest[~rest.event_id.isin(set(near.event_id))]

    # val: whole groups of spatially connected activations, in hash order
    events = sorted(set(rest.event_id))
    parent = {e: e for e in events}

    def find(e):
        while parent[e] != e:
            e = parent[e]
        return e

    ev = rest.event_id.tolist()
    for i, j in overlaps(rest.geometry.values, rest.geometry.values):
        a, b = sorted((find(ev[i]), find(ev[j])))
        parent[b] = a  # the root stays the smallest event_id of the group
    groups = {}
    for e in events:
        groups.setdefault(find(e), []).append(e)
    val = set()
    for root in sorted(groups, key=sha):
        if len(val) >= math.ceil(VAL_SHARE * len(events)):
            break
        val.update(groups[root])

    queues = {e: ranked(g)[:MAX_PER_EVENT] for e, g in rest.groupby("event_id")}
    val_order = round_robin(queues, val)
    put(val_order, "val")

    pool = rest[~rest.event_id.isin(val)]
    usable = pool.valid_fraction >= MIN_VALID
    put(pool[~usable].tile, "dropped", "low_valid_label")
    queues = {e: ranked(g)[:cap] for e, g in pool[usable].groupby("event_id")}
    train_order = round_robin(queues, set(events) - val)
    assert len(train_order) >= n_train, f"only {len(train_order)} train candidates"
    train_order = train_order[:n_train]
    put(train_order, "train")

    rank = {t: i for order in (val_order, train_order) for i, t in enumerate(order)}
    b = pd.DataFrame(shapely.bounds(cat.geometry.values), columns=OUT[-4:]).round(6)
    out = pd.concat([cat[["tile", "event_id"]], b], axis=1)
    out = out.assign(split=out.tile.map(split), reason=out.tile.map(reason))
    out["rank"] = out.tile.map(rank).astype("Int64")
    return out.dropna(subset="split")[OUT].reset_index(drop=True)


def make_extra(cat, out, n=3000):
    """The next n tiles of `train`'s own round-robin once each activation may give MAX_EXTRA."""
    train = out[out.split == "train"]
    more = make_splits(cat, len(train) + n, MAX_EXTRA)
    more = more[more.split == "train"]
    first = more[more["rank"] < len(train)]
    assert set(first.tile) == set(train.tile), "the cap of `train` was reached before its end"
    return more[more["rank"] >= len(train)].assign(split="train_extra")


def to_csv(out):
    return out.to_csv(index=False, lineterminator="\n", float_format="%.6f").encode()


def load(cache=CACHE):
    for name, want in SHA256.items():
        with open(cache / name, "rb") as f:
            got = hashlib.file_digest(f, "sha256").hexdigest()
        if got != want:
            raise SystemExit(f"{name}: SHA-256 {got} differs from the pinned {want}")
    cat = pd.read_parquet(cache / "tile_catalog.parquet")
    cat["geometry"] = shapely.from_wkb(cat.geometry.values)
    chips = pd.read_csv(
        cache / "data_tiles_s256_st128.csv",
        usecols=[
            "tile_id",
            "modality",
            "image_time",
            "x",
            "y",
            "positive_proportion",
            "valid_proportion",
        ],
    )
    chips = chips[(chips.modality == "s1rtc") & (chips.image_time == "post")]
    chips["tile"] = chips.tile_id.str.split("_").str[0]
    wet = chips.groupby("tile").positive_proportion.mean()  # all water: permanent and flood
    # the 16 non-overlapping chips, so every pixel of the 1024 tile counts once
    grid = chips[(chips.x % 256 == 0) & (chips.y % 256 == 0)].groupby("tile").valid_proportion
    assert (grid.size() == 16).all(), "tiles without exactly 16 non-overlapping chips"
    cat["valid_fraction"] = codes(cat).map(grid.mean())
    cat["positive_proportion"] = codes(cat).map(wet)
    assert cat.positive_proportion.notna().all(), "tiles without s1rtc post chips"
    return cat


if __name__ == "__main__":
    cat = load()
    out = make_splits(cat)
    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "data" / "splits.csv").write_bytes(to_csv(out))
    (ROOT / "data" / "splits_extra.csv").write_bytes(to_csv(make_extra(cat, out)))
    print(out.groupby(["split", "reason"]).size().to_string())
    print("activations:", out.groupby("split").event_id.nunique().to_dict())
    non_vn = cat[~cat.event_id.isin(VN_EVENTS)].groupby("event_id").size()
    n_val = (out.split == "val").sum()
    print(
        "capped candidates:",
        non_vn.clip(upper=MAX_PER_EVENT).sum(),
        "minus val:",
        non_vn.clip(upper=MAX_PER_EVENT).sum() - n_val,
    )
