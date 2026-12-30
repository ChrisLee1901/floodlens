import csv
import json
from collections import Counter

import numpy as np
import onnxruntime as ort
import pytest
import torch
import train
from session import Session

import data
from floodlens.preprocess import STD, dequantize, make_input


@pytest.fixture(autouse=True)
def no_real_runs(monkeypatch):
    """Do not resume from Kaggle results downloaded to runs/ on this machine."""
    monkeypatch.setattr(train, "find", lambda job: None)


def fake_tile(seed, size=1024):
    """Flood is a dark square in the post image that was bright before; river dark in both."""
    rng = np.random.default_rng(seed)
    db = np.stack([np.full((size, size), v, "float32") for v in (-7, -13, -7, -13)])
    label = np.zeros((size, size), "uint8")
    i, j = rng.integers(0, size // 2, 2)
    label[i : i + size // 2, j : j + size // 2] = 2
    db[2:, label == 2] = [[-16], [-24]]
    label[:, : size // 8] = 1
    db[:, label == 1] = [[-17], [-25], [-17], [-25]]
    db += rng.normal(0, 1, db.shape)
    label[-size // 16 :] = 255
    return np.concatenate([data.quantize(10 ** (db / 10)), label[None]])


def test_crops_are_redrawn_until_enough_of_the_label_is_valid():
    tile = np.ones((5, 1024, 1024), "uint8")
    tile[4] = 255
    tile[4, :300, :300] = 2
    crops = train.Crops({"a": tile}, size=512, per_tile=40, seed=0)
    shares = [(crops[i][1] != 255).float().mean().item() for i in range(len(crops))]
    assert len(shares) == 40
    # a blind draw has under 10% valid label about half of the time
    assert np.mean([s >= train.MIN_VALID for s in shares]) > 0.9


def test_crops_give_up_on_a_tile_with_almost_no_label():
    tile = np.ones((5, 1024, 1024), "uint8")
    tile[4] = 255
    tile[4, 0, 0] = 2
    x, y = train.Crops({"a": tile}, size=512, per_tile=1, seed=0)[0]
    assert x.shape == (4, 512, 512) and y.shape == (512, 512)


def test_crops_flip_image_and_label_together_and_change_per_epoch():
    rng = np.random.default_rng(0)
    tile = rng.integers(1, 256, (5, 1024, 1024)).astype("uint8")
    tile[4] = tile[3]  # the label copies post_vh, so any misalignment shows
    crops = train.Crops({"a": tile}, size=64, per_tile=30, seed=0, noise=False)
    lut = make_input(*(dequantize(np.tile(np.arange(256, dtype="uint8"), (2, 1, 1))),) * 2)[3, 0]
    seen = set()
    for i in range(len(crops)):
        x, y = crops[i]
        np.testing.assert_allclose(x[3].numpy(), lut[y.numpy()], atol=1e-6)
        seen.add(tuple(y[0, :4].tolist()))
    assert len(seen) == 30
    first = crops[0][1]
    assert torch.equal(first, crops[0][1])  # reproducible within an epoch
    crops.epoch = 1
    assert not torch.equal(first, crops[0][1])


def test_the_lookup_table_is_bit_identical_to_make_input():
    codes = np.random.default_rng(0).integers(0, 256, (4, 64, 64)).astype("uint8")
    codes[:, 0, :4] = 0, 1, 254, 255
    linear = dequantize(codes)
    want = make_input(linear[:2], linear[2:])
    got = train._normalised(codes)
    assert got.dtype == want.dtype and np.array_equal(got, want)


def test_noise_is_one_offset_per_date_and_speckle_in_half_of_the_crops():
    tile = np.full((5, 64, 64), 100, "uint8")
    tile[4] = 0
    tile[:4, :8, :8] = 0  # no data
    clean, noisy = (
        train.Crops({"a": tile}, size=64, per_tile=200, seed=0, noise=n) for n in (False, True)
    )
    std = np.tile(STD, (2, 1, 1))
    speckled, offsets = 0, []
    for i in range(200):
        (x, y), (z, w) = clean[i], noisy[i]
        assert torch.equal(y, w)
        db = (z - x).numpy() * std
        hole = x.numpy() == make_input(*np.full((2, 2, 1, 1), np.nan))[0, 0, 0]
        assert hole.sum() == 4 * 64 and (db[hole] == 0).all()
        values = [db[c][~hole[c]] for c in range(4)]
        if values[0].std() > 0.5:
            speckled += 1
            assert all(0.9 < v.std() < 1.1 for v in values)
        else:
            assert all(v.std() < 1e-4 for v in values)
            d = [v.mean() for v in values]
            assert d[0] == pytest.approx(d[1], abs=1e-4) and d[2] == pytest.approx(d[3], abs=1e-4)
            offsets.append((d[0], d[2]))
    assert 70 < speckled < 130
    offsets = np.array(offsets)
    assert np.abs(offsets).max() <= 1.001 and offsets.min() < -0.8 and offsets.max() > 0.8
    assert np.abs(offsets[:, 0] - offsets[:, 1]).max() > 0.5  # the dates are drawn apart


def test_noise_never_leaves_the_range_of_the_codes():
    tile = np.zeros((5, 64, 64), "uint8")
    tile[:4, :32], tile[:4, 32:] = 1, 255
    ends = train._normalised(tile[:4])
    lo, hi = ends.min(axis=(1, 2)), ends.max(axis=(1, 2))
    crops = train.Crops({"a": tile}, size=64, per_tile=20, seed=0)
    for i in range(20):
        x = crops[i][0].numpy()
        assert (x.min(axis=(1, 2)) >= lo).all() and (x.max(axis=(1, 2)) <= hi).all()


def test_draws_follow_the_shares_of_the_groups():
    groups = ["flood"] * 2 + ["no_flood"] * 6 + ["dry"] * 2
    shares = {"flood": 0.5, "no_flood": 0.4, "dry": 0.1}
    weights = train.tile_weights(groups, shares)
    assert weights.sum() == pytest.approx(1) and weights[0] == pytest.approx(0.25)
    without_dry = train.tile_weights(groups[:8], shares)
    assert without_dry[:2].sum() == pytest.approx(5 / 9)  # still 5 : 4

    tiles = {str(k): np.full((5, 8, 8), k, "uint8") for k in range(10)}
    crops = train.Crops(tiles, size=8, per_tile=400, seed=0, weights=weights, noise=False)
    assert len(crops) == 4000
    first = [int(crops[i][1][0, 0]) for i in range(len(crops))]
    drawn = Counter(groups[k] for k in first)
    for group, share in shares.items():
        assert drawn[group] / 4000 == pytest.approx(share, abs=0.03)
    crops.epoch = 1
    assert [int(crops[i][1][0, 0]) for i in range(50)] != first[:50]
    crops.epoch = 0
    assert [int(crops[i][1][0, 0]) for i in range(50)] == first[:50]


def test_post_only_does_not_see_the_image_before():
    full, post = train.build_model(None).eval(), train.build_model(None, pre=False).eval()
    assert isinstance(post, train.PostOnly) and full.state_dict().keys() == post.state_dict().keys()
    x = torch.randn(1, 4, 64, 64)
    other = x.clone()
    other[:, :2] = torch.randn(1, 2, 64, 64)
    with torch.no_grad():
        assert torch.equal(post(x), post(other))
        assert not torch.equal(full(x), full(other))


def test_loss_ignores_255_and_survives_a_batch_without_labels():
    logits = torch.randn(2, 3, 8, 8, requires_grad=True)
    label = torch.zeros(2, 8, 8, dtype=torch.long)
    label[:, 4:] = 255
    changed = logits.detach().clone()
    changed[:, :, 4:] = 9
    assert train.loss_fn(logits, label).item() == pytest.approx(
        train.loss_fn(changed, label).item()
    )
    empty = train.loss_fn(logits, torch.full_like(label, 255))
    empty.backward()
    assert empty.item() == 0 and torch.isfinite(logits.grad).all()  # pyright: ignore
    perfect = torch.nn.functional.one_hot(label % 255, 3).permute(0, 3, 1, 2) * 50.0
    assert train.loss_fn(perfect, label).item() < 1e-3


def event_tiles(split, n):
    """n tiles of one event of the split: val_macro needs three of them."""
    names = data.split_tiles(split)
    event = next(e for e, k in Counter(t.split("-")[0] for t in names).items() if k >= n)
    return [t for t in names if t.split("-")[0] == event][:n]


def data_folder(out, n_val=3):
    """The output of the data notebook: 2 train tiles, 1 dry_train tile and n_val val tiles."""
    out.mkdir()
    for split, names in (("train", data.split_tiles("train", 2)), ("val", event_tiles("val", 3))):
        names = names if split == "train" else names[:n_val]
        data.write_split(split, {t: fake_tile(k) for k, t in enumerate(names)}, out)
    name = next(iter(data._dry_passes().values())).names[0]
    data.write_split("dry_train", {name: fake_tile(2)}, out)
    Session(out, "data", elapsed0=0).write(finished=True)
    return out


@pytest.fixture
def folder(tmp_path):
    return data_folder(tmp_path / "data")


SMALL = {"weights": None, "per_tile": 4, "batch": 4, "workers": 0, "crop": 64}


def load(path):
    return torch.load(path, weights_only=True)


def test_train_then_resume_gives_the_same_model_as_one_run(folder, tmp_path):
    whole = train.main(tmp_path / "whole", folder, epochs=2, **SMALL)
    assert whole["finished"]

    first = tmp_path / "s1"

    class OutOfTime(Session):
        def run_epochs(self, start, total, step):
            super().run_epochs(start, 1, step)
            self.write(finished=False, epoch=1)
            return False

    half = train.main(first, folder, epochs=2, session_class=OutOfTime, **SMALL)
    assert not half["finished"] and half["epoch"] == 1
    rest = train.main(tmp_path / "s2", folder, previous=first, epochs=2, **SMALL)
    assert rest["finished"] and rest["epoch"] == 2 and rest["session"] == 2

    for name, key in (("best.pt", "model"), ("checkpoint.pt", "ema"), ("checkpoint.pt", "model")):
        a, b = (load(tmp_path / d / name)[key] for d in ("whole", "s2"))
        for k in a:
            torch.testing.assert_close(a[k], b[k])
    rows = list(csv.DictReader((tmp_path / "s2/metrics.csv").open()))
    assert [r["epoch"] for r in rows] == ["1", "2"] and "val_flood_iou" in rows[0]
    for name in ("curves.png", "samples.png", "env.json", "checkpoint.pt", "model-fp32.onnx"):
        assert (tmp_path / "s2" / name).stat().st_size > 0
    env = json.loads((tmp_path / "s2/env.json").read_text())
    assert env["packages"]["timm"] == "1.0.32" and env["train_tiles"] == 3
    assert env["dry_train_tiles"] == 1 and len(env["splits_sha256"]) == 64
    assert env["onnx_vs_torch_max_logit_gap"] <= 1e-3

    # val_per_tile.json is that of the best epoch
    per_tile = json.loads((tmp_path / "s2/val_per_tile.json").read_text())
    assert set(per_tile) == set(event_tiles("val", 3))
    macro = train.macro_flood_iou({"e": np.array(list(per_tile.values()))})
    assert max(float(r["val_macro"]) for r in rows) == pytest.approx(macro, abs=1e-5)


def test_the_saved_model_is_the_moving_average(folder, tmp_path):
    train.main(tmp_path / "out", folder, epochs=1, **SMALL)
    best, state = load(tmp_path / "out/best.pt")["model"], load(tmp_path / "out/checkpoint.pt")
    assert all(torch.equal(v, state["ema"][f"module.{k}"]) for k, v in best.items())
    assert not all(torch.equal(v, state["model"][k]) for k, v in best.items())


@pytest.mark.parametrize("run, dry", [("post_only", 1), ("no_dry", 0)])
def test_the_other_runs(folder, tmp_path, run, dry):
    assert train.main(tmp_path / run, folder, run=run, epochs=1, **SMALL)["finished"]
    env = json.loads((tmp_path / run / "env.json").read_text())
    assert env["run"] == run and env["dry_train_tiles"] == dry and env["train_tiles"] == 2 + dry
    session = ort.InferenceSession(tmp_path / run / "model-fp32.onnx")
    x = np.random.default_rng(0).normal(size=(1, 4, 512, 512)).astype("float32")
    other = x.copy()
    other[:, :2] += 1
    a, b = (np.asarray(session.run(None, {"input": v})[0]) for v in (x, other))
    assert np.array_equal(a, b) == (run == "post_only")


def no_training(*args):
    raise AssertionError("trained")


def test_a_failed_export_is_not_finished_and_only_the_export_is_redone(
    folder, tmp_path, monkeypatch
):
    def broken(model, path):
        progress = json.loads((path.parent / "progress.json").read_text())
        assert not progress["finished"]  # a killed process must not leave a finished run
        raise RuntimeError("no ONNX today")

    real = train.export
    monkeypatch.setattr(train, "export", broken)
    first = train.main(tmp_path / "s1", folder, epochs=1, **SMALL)
    assert not first["finished"] and first["epoch"] == 1 and "no ONNX today" in first["error"]

    monkeypatch.setattr(train, "loss_fn", no_training)
    again = train.main(tmp_path / "s2", folder, previous=tmp_path / "s1", epochs=1, **SMALL)
    assert not again["finished"] and again["session"] == 2

    monkeypatch.setattr(train, "export", real)
    last = train.main(tmp_path / "s3", folder, previous=tmp_path / "s2", epochs=1, **SMALL)
    assert last["finished"] and last["session"] == 3 and "error" not in last
    for name in ("model-fp32.onnx", "metrics.csv", "checkpoint.pt", "val_per_tile.json"):
        assert (tmp_path / "s3" / name).stat().st_size > 0


def test_a_val_split_that_cannot_be_scored_is_an_error(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "loss_fn", no_training)  # found before the first epoch
    folder = data_folder(tmp_path / "data", n_val=2)
    with pytest.raises(RuntimeError, match="val_macro"):
        train.main(tmp_path / "out", folder, epochs=1, **SMALL)


def test_loss_falls_in_20_steps():
    torch.manual_seed(0)
    crops = train.Crops({str(k): fake_tile(k, 256) for k in range(4)}, 128, per_tile=1, seed=0)
    x, y = (torch.stack(v) for v in zip(*(crops[i] for i in range(4)), strict=True))
    model = train.build_model(None)
    opt = torch.optim.AdamW(model.parameters(), 1e-3)
    losses = []
    for _ in range(20):
        opt.zero_grad()
        loss = train.loss_fn(model(x), y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.6 * losses[0]


def test_validation_scores_all_four_quarters_of_each_tile_by_argmax():
    class Threshold(torch.nn.Module):
        def forward(self, x):  # flood where post_vh is dark and pre_vh was not
            flood = (x[:, 3] < -0.3) & (x[:, 1] > 0)
            river = (x[:, 3] < -0.3) & (x[:, 1] < -0.3)
            # flood wins the argmax with a probability under the 0.5 threshold of the live rule
            return torch.stack([~river * 1.0, river * 50.0, flood * 1.1], 1)

    tile = fake_tile(0)
    out = train.validate(Threshold(), {"a": tile, "b": tile}, torch.device("cpu"))
    assert list(out) == ["a", "b"] and np.array_equal(out["a"], out["b"])
    c = out["a"]
    assert c.sum() == (tile[4] != 255).sum()  # every labelled pixel of the 1024 tile, once
    assert np.trace(c) / c.sum() > 0.99


def test_projection_uses_the_latest_epoch_for_what_is_left():
    history = [{"seconds": 100.0}, {"seconds": 200.0}]
    assert train.projected_hours(history, epochs=10) == pytest.approx((300 + 8 * 200) / 3600)


def test_too_slow_a_run_stops_after_one_epoch_and_can_be_resumed(folder, tmp_path):
    p = train.main(tmp_path / "slow", folder, epochs=2, max_hours=0, **SMALL)
    assert not p["finished"] and p["epoch"] == 1
    assert "projected" in p["error"] and "MAX_GPU_HOURS" in p["error"]
    rest = train.main(tmp_path / "s2", folder, previous=tmp_path / "slow", epochs=2, **SMALL)
    assert rest["finished"] and rest["epoch"] == 2 and "error" not in rest
