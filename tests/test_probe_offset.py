import csv

import numpy as np
import probe_offset
import pytest

import data


def rows():
    with data.SPLITS.open(encoding="utf-8", newline="") as f:
        return {r["tile"]: r["split"] for r in csv.DictReader(f)}


def test_order_is_fixed_and_only_holds_the_two_allowed_splits():
    probe_offset.unlock_agree()
    split = rows()
    for name in ("vn_dev", "vn_agree"):
        order = probe_offset.order(name)
        assert order == probe_offset.order(name)
        assert len(order) == list(split.values()).count(name)
        assert {split[t] for t in order} == {name}


def test_vn_test_stays_locked():
    probe_offset.unlock_agree()
    locked = next(t for t, s in rows().items() if s == "vn_test")
    with pytest.raises(PermissionError):
        probe_offset.order("vn_test")
    with pytest.raises(PermissionError):
        data.read_geoid(locked)
    with pytest.raises(PermissionError):
        probe_offset.compare(locked)


@pytest.fixture(autouse=True)
def restore_guard(monkeypatch):
    monkeypatch.setattr(data, "ALLOWED", data.ALLOWED)


def test_offset_is_the_db_difference_on_pixels_both_have():
    geoid = np.full((2, 4, 4), 0.1, "float32")
    ours = geoid * np.array([2.0, 0.5], "float32").reshape(2, 1, 1)
    ours[0, 0, 0] = np.nan
    geoid[0, 0, 1] = 0  # GEOID's "no data"
    diff = probe_offset.db_difference(ours, geoid)
    assert [d.size for d in diff] == [14, 16]
    assert [np.median(d) for d in diff] == pytest.approx([3.0103, -3.0103], abs=1e-3)


def test_product_names_become_item_ids_and_two_orbits_are_refused():
    name = "S1A_IW_GRDH_1SDV_20240912T225114_20240912T225139_055638_06CAF6_9DAA_COG"
    want = {"S1A_IW_GRDH_1SDV_20240912T225114_20240912T225139_055638_06CAF6_rtc"}
    assert probe_offset.item_ids([name]) == want
    with pytest.raises(data.BadTile):
        probe_offset.item_ids([name, name.replace("055638", "055639")])


def test_offset_by_level_separates_dark_water_from_land():
    geoid = np.full((2, 40, 40), 10**-1.2, "float32")  # land, -12 dB, no offset
    ours = geoid.copy()
    geoid[1, :, :20], ours[1, :, :20] = 10**-3.2, 10**-2.6  # water: -32 against -26 dB
    vv, vh = probe_offset.by_level([(ours, geoid)])
    assert [(r["from_db"], r["to_db"]) for r in vv] == [(-15, -10)]
    assert vv[0]["median"] == pytest.approx(0, abs=1e-4)
    dark = next(r for r in vh if r["to_db"] == -25)
    assert dark["median"] == pytest.approx(6, abs=1e-3)
    assert dark["share"] == pytest.approx(0.45, abs=0.06)
