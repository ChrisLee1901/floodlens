import numpy as np

from floodlens.baselines import change_rule, load_thresholds, otsu


def image(vh_db, shape=(9, 9)):
    """(2, H, W) linear image with a constant VH level."""
    x = np.full((2, *shape), 0.1)
    x[1] = 10 ** (np.asarray(vh_db) / 10)
    return x


def test_change_rule_needs_both_dark_and_dropped():
    pre = image(-12)
    assert change_rule(pre, image(-22), -19, 3).all()
    assert not change_rule(pre, image(-18), -19, 3).any()  # dropped but not dark enough
    assert not change_rule(image(-21), image(-22), -19, 3).any()  # dark already, no drop


def test_change_rule_smooths_5x5_on_linear_scale():
    pre, post = image(-12), image(-30)
    post[1, 4, 4] = 1.0  # one bright pixel: linear mean (24*0.001 + 1)/25 is -13.9 dB
    mask = change_rule(pre, post, -19, 3)
    assert not mask[2:7, 2:7].any()  # a median or a mean in dB would still flag these
    assert mask[0, 0] and mask[8, 8] and mask.dtype == bool


def test_change_rule_never_flags_missing_pixels():
    pre, post = image(-12), image(-30)
    pre[:, 0, 0] = np.nan
    post[:, 4, 4] = np.nan
    mask = change_rule(pre, post, -19, 3)
    assert not mask[0, 0] and not mask[4, 4]
    assert mask.sum() == 81 - 2  # neighbours average over the valid pixels only


def test_thresholds_come_from_config(tmp_path):
    path = tmp_path / "baseline.toml"
    path.write_text("[change_rule]\nvh_max = -21\ndrop_min = 5\n")
    assert load_thresholds(path) == (-21, 5)


def test_repo_thresholds_are_in_the_sweep_range():
    vh_max, drop_min = load_thresholds()
    assert -23 <= vh_max <= -15 and 1 <= drop_min <= 6


def test_otsu_splits_the_two_modes():
    post = image(-12, (20, 20))
    post[1, :10] = 10**-2.5
    mask = otsu(post)
    assert mask[:8].all() and not mask[12:].any()
    post[:, 0, 0] = np.nan
    assert not otsu(post)[0, 0]


def test_otsu_with_nothing_to_split():
    assert not otsu(image(-12)).any()
    assert not otsu(np.full((2, 5, 5), np.nan)).any()
