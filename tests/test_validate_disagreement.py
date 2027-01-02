import validate_disagreement as v


def unit(flagged, label=10.0, ours=10.0, iou=0.5):
    return {"label_km2": label, "v2_km2": ours, "label_iou": iou, "flagged": flagged}


def test_part_a_needs_15_eligible_units_and_at_most_30_percent_flagged():
    units = [unit(i < 4) for i in range(15)]
    assert v.verdict_a(units + [unit(True, iou=0.1), unit(True, label=1)])["passed"]
    assert not v.verdict_a(units[:14])["passed"]
    assert not v.verdict_a([unit(i < 5) for i in range(15)])["passed"]


def row(flagged, ours=30.0, unconfirmed=25.0, status=None):
    status = status or ("low_confidence" if flagged else "ok")
    return {"v2_km2": ours, "unconfirmed_km2": unconfirmed, "flagged": flagged, "status": status}


def test_part_b_needs_5_suspects_and_80_percent_flagged():
    flagged = [row(True)] * 4
    assert v.verdict_b(flagged + [row(False, ours=15, unconfirmed=12)])["passed"]
    assert not v.verdict_b(flagged)["passed"]  # 4 suspects: inconclusive
    assert not v.verdict_b(flagged[:3] + [row(False, ours=15, unconfirmed=12)] * 2)["passed"]


def test_part_b_fails_on_one_large_slip():
    assert not v.verdict_b([row(True)] * 9 + [row(False)])["passed"]


def test_a_pass_gfm_mostly_confirms_is_not_suspect():
    got = v.verdict_b([row(False, ours=30, unconfirmed=10)] + [row(True)] * 5)
    assert got["suspects"] == 5 and got["passed"]


def test_relative_orbit_of_a_product():
    name = "S1A_IW_GRDH_1SDV_20231015T225012_20231015T225037_050776_061E9A_1234"
    assert v.relative_orbit(name) == (50776 - 73) % 175 + 1
    assert v.relative_orbit("S1C" + name[3:]) == (50776 - 172) % 175 + 1
