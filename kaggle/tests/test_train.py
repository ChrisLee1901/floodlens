import csv
import json
import os
import re
import socket
import subprocess
import sys
import tomllib
from collections import Counter
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch
import train
from session import Session

import data
from floodlens import preprocess
from floodlens.preprocess import MEAN, STD, dequantize, make_input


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


def first_crop(crops, index):
    """Crops.__getitem__ as the runs up to i4_screen were trained; frozen, never edit."""
    rng = np.random.default_rng([crops.seed, crops.epoch, index])
    tile = crops.tiles[crops.order[index]]
    crop, share, at = tile, -1.0, (0, 0)
    for _ in range(20):
        i, j = rng.integers(0, np.array(tile.shape[1:]) - crops.size + 1)
        draw = tile[:, i : i + crops.size, j : j + crops.size]
        valid = float((draw[4] != 255).mean())
        if valid > share:
            crop, share, at = draw, valid, (i, j)
        if share >= 0.10:
            break
    turns = rng.integers(4)
    flip = rng.random() < 0.5

    def turned(a):
        a = np.rot90(a, turns, axes=(1, 2))
        return a[:, :, ::-1] if flip else a

    crop = turned(crop)
    x = train._normalised(crop[:4])
    if crops.noise:
        shift = rng.uniform(-1.0, 1.0, 2).astype("float32")
        add = np.broadcast_to(shift.repeat(2)[:, None, None], x.shape)
        if rng.random() < 0.5:
            add = add + 1.0 * rng.standard_normal(x.shape, dtype="float32")
        std = np.tile(STD, (2, 1, 1))
        lo, hi = (np.tile(train._LUT[:, k], 2)[:, None, None] for k in (1, 255))
        x = np.where(crop[:4] > 0, np.clip(x + add / std, lo, hi), x)
    if crops.channels:
        name, (i, j) = crops.names[crops.order[index]], at
        window = (slice(None), slice(i, i + crops.size), slice(j, j + crops.size))
        layers = {k: turned(v[name][window]) for k, v in crops.aux.items()}
        x = np.concatenate([x, first_aux_channels(x, layers, crops.channels)])
    return x, crop[4].astype("int64")


def first_aux_channels(x, layers, channels):
    """preprocess.aux_channels of the same runs; frozen, never edit."""
    out = np.empty((len(channels), *x.shape[1:]), "float32")
    diffs = {}
    for k, channel in enumerate(channels):
        name, lo, hi = channel["name"], channel["min"], channel["max"]
        codes = layers[preprocess.LAYER[name]]
        if preprocess.LAYER[name] != "stats":
            band, table = preprocess._table(name, lo, hi)
            out[k] = table[codes[band]]
            continue
        pol = ("vv", "vh").index(name[-2:])
        post = x[2 + pol]
        if pol not in diffs:
            diffs[pol] = post * STD[pol] + MEAN[pol]
            diffs[pol] -= preprocess._MEDIAN[codes[pol]]
        if name.startswith("z_"):
            value = diffs[pol] * preprocess._PER_SD[codes[2 + pol]]
        else:
            value = diffs[pol].copy()
        np.clip(value, lo, hi, out=value)
        value -= lo
        value *= 4 / (hi - lo)
        value -= 2
        np.copyto(value, 0, where=(post == 0) | np.isnan(value))
        out[k] = value
    return out


@pytest.mark.parametrize("noise", [True, False])
@pytest.mark.parametrize(
    "aux", [[], ["stats"], ["cover"], ["stats", "cover", "terrain", "optical"]]
)
def test_crops_stay_bit_identical_to_those_of_the_first_runs(aux, noise):
    """Runs are compared with baselines trained on these very crops."""
    rng = np.random.default_rng(0)
    groups = tomllib.loads(train.INPUTS.read_text("utf-8"))
    channels = [c for g in aux for c in groups[g]]
    bands = {"stats": 4, "static": 3, "optical": 3}
    tiles, layers = {}, {k: {} for k in bands}
    for name in "abc":
        tile = rng.integers(0, 256, (5, 220, 220), dtype="uint8")  # 0: no data, missing
        tile[:4, :50] = 0
        tile[4] = np.where(rng.random((220, 220)) < 0.88, 255, 2)  # some crops are drawn again
        tiles[name] = tile
        for layer, k in bands.items():
            layers[layer][name] = rng.integers(0, 256, (k, 220, 220), dtype="uint8")
        cover = [0, *(c for codes in preprocess.COVER.values() for c in codes)]
        layers["static"][name][0] = rng.choice(np.array(cover, "uint8"), (220, 220))
        layers["stats"][name][:, :, :30] = 0
    for size in (150, 64):  # 150 is no multiple of preprocess.ROWS
        crops = train.Crops(tiles, size, 8, seed=1, noise=noise, aux=layers, channels=channels)
        for epoch in (0, 5):
            crops.epoch = epoch
            for i in range(len(crops)):
                (x, y), (want_x, want_y) = crops[i], first_crop(crops, i)
                assert x.dtype == torch.float32 and y.dtype == torch.int64
                assert x.shape == want_x.shape and x.numpy().tobytes() == want_x.tobytes()
                assert np.array_equal(y.numpy(), want_y)
    if channels:  # as in validation and live runs: a whole image, not square
        x = train._normalised(tiles["a"][:4, :, :90])
        cut = {k: v["a"][:, :, :90] for k, v in layers.items()}
        got = preprocess.aux_channels(x, cut, channels)
        assert got.tobytes() == first_aux_channels(x, cut, channels).tobytes()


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
    val = event_tiles("val", max(3, n_val))
    for split, names in (("train", data.split_tiles("train", 2)), ("val", val)):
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
    assert not (first / "best.pt").exists()  # only the last epoch is scored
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

    # only the last epoch is scored, and best.pt and val_per_tile.json are its
    assert rows[0]["val_macro"] == rows[0]["val_flood_iou"] == ""
    assert load(tmp_path / "s2/best.pt")["epoch"] == 2
    per_tile = json.loads((tmp_path / "s2/val_per_tile.json").read_text())
    assert set(per_tile) == set(event_tiles("val", 3))
    macro = train.macro_flood_iou({"e": np.array(list(per_tile.values()))})
    assert float(rows[1]["val_macro"]) == pytest.approx(macro, abs=1e-5)


def test_each_epoch_prints_its_wait_for_the_loader_and_records_no_new_column(
    folder, tmp_path, capsys
):
    train.main(tmp_path / "out", folder, epochs=2, **SMALL)
    out = capsys.readouterr().out
    assert len(re.findall(r"^loader wait \d+\.\d s$", out, re.M)) == 2
    header = (tmp_path / "out/metrics.csv").read_text().splitlines()[0]
    assert header == "epoch,loss,val_macro,val_flood_iou,lr,seconds"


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
    def broken(model, path, channels):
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


def test_the_batches_of_two_ranks_make_up_those_of_one_process():
    tiles = {str(k): np.full((5, 8, 8), k, "uint8") for k in range(7)}
    crops = train.Crops(tiles, size=8, per_tile=3, seed=0)
    crops.epoch = 3
    whole, *parts = (
        [x for x, _ in train.batches(crops, 4, 0, rank, world)]
        for rank, world in ((0, 1), (0, 2), (1, 2))
    )
    assert [len(x) for x in whole] == [4] * 5  # 21 crops: the last one is left out
    assert [[len(x) for x in part] for part in parts] == [[2] * 5] * 2
    for x, a, b in zip(whole, *parts, strict=True):
        assert torch.equal(x[::2], a) and torch.equal(x[1::2], b)


# session_age: the ranks would disagree about the time, and one would wait for the other for ever
RANK = """
import os, sys, train
from pathlib import Path
work, tiles, hours, *previous = sys.argv[1:]
if os.environ["RANK"] == "1":
    train.session_age = lambda: 1e6
if os.environ["RANK"] == os.environ.get("NAN_RANK"):
    train.loss_fn = lambda logits, label: logits.sum() * float("nan")
small = {"weights": None, "per_tile": 4, "batch": 4, "workers": 0, "crop": 64}
train.main(Path(work), Path(tiles), *map(Path, previous), epochs=2, max_hours=float(hours), **small)
"""


def two_ranks(*args):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = os.environ | {"PYTHONPATH": os.pathsep.join(sys.path), "WORLD_SIZE": "2"}
    env |= {"MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port), "OMP_NUM_THREADS": "1"}
    cmd = [sys.executable, "-c", RANK, *map(str, args)]
    ranks = [subprocess.Popen(cmd, env=env | {"RANK": str(k)}) for k in range(2)]
    try:
        assert [p.wait(timeout=240) for p in ranks] == [0, 0]
    finally:
        for p in ranks:
            p.kill()


def test_two_ranks_stop_together_and_resume(folder, tmp_path):
    two_ranks(tmp_path / "s1", folder, 0)
    progress = json.loads((tmp_path / "s1/progress.json").read_text())
    assert not progress["finished"] and progress["epoch"] == 1 and "projected" in progress["error"]

    two_ranks(tmp_path / "s2", folder, 1000, tmp_path / "s1")
    progress = json.loads((tmp_path / "s2/progress.json").read_text())
    assert progress["finished"] and progress["epoch"] == 2 and progress["job"] == "full"
    env = json.loads((tmp_path / "s2/env.json").read_text())
    assert env["processes"] == 2 and env["settings"]["batch"] == 4
    # every val tile was scored, by one rank or the other
    assert list(json.loads((tmp_path / "s2/val_per_tile.json").read_text())) == sorted(
        event_tiles("val", 3)
    )
    keys = load(tmp_path / "s2/best.pt")["model"].keys()
    assert keys == train.build_model(None).state_dict().keys()  # no "module." prefix


def test_a_nan_loss_stops_the_run_and_keeps_the_last_good_checkpoint(folder, tmp_path, monkeypatch):
    real, calls = train.loss_fn, []

    def diverging(logits, label):
        calls.append(1)  # 4 batches an epoch: NaN from the second, which is also the last
        return real(logits, label) * (float("nan") if len(calls) > 4 else 1)

    monkeypatch.setattr(train, "loss_fn", diverging)
    p = train.main(tmp_path / "out", folder, epochs=2, **SMALL)
    assert not p["finished"] and p["epoch"] == 1 and "loss is nan in epoch 2" in p["error"]
    saved = load(tmp_path / "out/checkpoint.pt")
    assert len(saved["history"]) == 1
    assert all(v.isfinite().all() for v in saved["model"].values())
    assert not (tmp_path / "out/best.pt").exists()


def test_a_nan_loss_on_one_rank_stops_both(folder, tmp_path, monkeypatch):
    monkeypatch.setenv("NAN_RANK", "1")
    two_ranks(tmp_path / "s1", folder, 1000)  # both exit with 0
    p = json.loads((tmp_path / "s1/progress.json").read_text())
    assert not p["finished"] and p["epoch"] == 0 and "loss is nan" in p["error"]
    assert not (tmp_path / "s1/checkpoint.pt").exists()


def test_a_session_that_is_over_before_the_first_epoch_is_no_error(folder, tmp_path, monkeypatch):
    monkeypatch.setattr(train, "session_age", lambda: 1e6)
    p = train.main(tmp_path / "out", folder, epochs=1, **SMALL)
    assert not p["finished"] and p["epoch"] == 0 and "error" not in p


def test_a_crash_between_best_and_checkpoint_is_repaired(folder, tmp_path):
    class OutOfTime(Session):
        def run_epochs(self, start, total, step):
            super().run_epochs(start, 1, step)
            return False

    one = tmp_path / "s1"
    train.main(one, folder, epochs=2, session_class=OutOfTime, **SMALL)
    # the session saved best.pt of epoch 2 and died before the checkpoint
    torch.save({"model": {}, "epoch": 2}, one / "best.pt")
    (one / "val_per_tile.json").write_text("{}", "utf-8")
    assert train.main(tmp_path / "s2", folder, previous=one, epochs=2, **SMALL)["finished"]
    assert load(tmp_path / "s2/best.pt")["model"]
    assert json.loads((tmp_path / "s2/val_per_tile.json").read_text())


# --- settings of a run


def test_the_runs_of_v1_keep_their_settings_and_the_curve_runs_are_small():
    full = train.run_config("full")
    assert full == {
        "epochs": 20,
        "per_tile": 4,
        "batch": 16,
        "lr": 1e-3,
        "ema": 0.999,
        "shares": {"flood": 0.5, "no_flood": 0.4, "dry": 0.1},
        "pre": True,
        "dry": True,
        "aux": [],
        "arch": "resnet18",
        "tiles": 3000,
        "gpus": 2,
    }
    assert train.run_config("m0_750") == full | {"tiles": 750, "gpus": 1}


def sweep_file(tmp_path, monkeypatch, text):
    path = tmp_path / "sweep.toml"
    path.write_text(text, "utf-8")
    monkeypatch.setattr(train, "SWEEP", path)


def test_an_unknown_setting_is_an_error(tmp_path, monkeypatch):
    sweep_file(tmp_path, monkeypatch, "[runs.x]\ntile = 5\n")
    with pytest.raises(ValueError, match="tile"):
        train.run_config("x")


def test_tiles_takes_the_lowest_ranks_and_all_of_dry_train(folder, tmp_path, monkeypatch):
    sweep_file(tmp_path, monkeypatch, "[runs.one]\ntiles = 1\ngpus = 1\n")
    seen = []

    class Spy(train.Crops):
        def __init__(self, tiles, *args, **kwargs):
            seen.extend(tiles)
            super().__init__(tiles, *args, **kwargs)

    monkeypatch.setattr(train, "Crops", Spy)
    assert train.main(tmp_path / "out", folder, run="one", epochs=1, **SMALL)["finished"]
    dry = next(iter(data._dry_passes().values())).names[0]
    assert seen == [*data.split_tiles("train", 1), dry]
    env = json.loads((tmp_path / "out/env.json").read_text())
    assert env["train_tiles"] == 2 and env["dry_train_tiles"] == 1
    assert env["settings"]["tiles"] == 1 and env["settings"]["gpus"] == 1


# --- start(): one run in processes of its own


def test_start_on_one_gpu_needs_no_torch_launcher(tmp_path, monkeypatch):
    calls = []

    def follow(cmd, env, tag):
        calls.append((cmd, env, tag))
        Session(tmp_path / "w/m0_750", "m0_750", elapsed0=0).write(finished=True)
        return 0

    monkeypatch.setattr(train, "follow", follow)
    assert train.start("m0_750", tmp_path / "w", tmp_path / "tiles", gpu=1) == (True, None)
    ((cmd, env, tag),) = calls
    assert "torch.distributed.run" not in cmd and cmd[1] == "kaggle/src/train.py"
    assert cmd[2:] == ["m0_750", str(tmp_path / "w/m0_750"), str(tmp_path / "tiles")]
    assert env == {
        "RANK": "0",
        "WORLD_SIZE": "1",
        "LOCAL_RANK": "0",
        "CUDA_VISIBLE_DEVICES": "1",
        "OMP_NUM_THREADS": "1",
    }
    assert tag == "[m0_750] "
    # a finished run is not started again
    assert train.start("m0_750", tmp_path / "w", tmp_path / "tiles", gpu=1) == (True, None)
    assert len(calls) == 1


def test_start_refuses_a_changed_setting_and_a_hyphen(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "follow", lambda cmd, env=None, tag="": 1)
    tiles = tmp_path / "tiles"
    failed = (False, "exit code 1, see the log")
    assert train.start("m0_750", tmp_path, tiles, gpu=0) == failed
    stored = json.loads((tmp_path / "m0_750/config.json").read_text())
    assert stored == train.run_config("m0_750")
    del stored["tiles"]  # a key that did not exist when the run started is legal
    (tmp_path / "m0_750/config.json").write_text(json.dumps(stored))
    assert train.start("m0_750", tmp_path, tiles, gpu=0) == failed
    (tmp_path / "m0_750/config.json").write_text(json.dumps(stored | {"lr": 1}))
    with pytest.raises(ValueError, match="lr"):
        train.start("m0_750", tmp_path, tiles, gpu=0)
    with pytest.raises(ValueError, match="m0-750"):
        train.start("m0-750", tmp_path, tiles, gpu=0)


# --- launch(): the notebook's side


@pytest.fixture
def children(monkeypatch, tmp_path):
    """launch() with fake training processes. `plan`: {run: (exit code, progress or None)}."""
    plan, calls = {}, []

    def follow(cmd):
        run, work, tiles, *previous = cmd[cmd.index("kaggle/src/train.py") + 1 :]
        calls.append((run, *previous))
        assert tiles == str(tmp_path / "tiles")
        assert "--master-port=" in " ".join(cmd)  # without it torch looks up the host name
        code, progress = plan.get(run, (0, {"finished": True}))
        if progress is not None:
            Path(work).mkdir(parents=True, exist_ok=True)
            Session(Path(work), run, elapsed0=0).write(**progress)
        return code

    monkeypatch.setattr(train, "follow", follow)
    monkeypatch.setattr(train, "need", lambda job: tmp_path / job)
    monkeypatch.setattr(train, "find", lambda job: None)
    monkeypatch.setattr(data, "unpack", lambda src, dst: None)
    return plan, calls


def test_launch_trains_the_three_runs_in_their_own_folders(children, tmp_path):
    children[0]["full"] = 1, {"finished": True}  # died on its way out, with all its files written
    (tmp_path / "out").mkdir()
    p = train.launch(tmp_path / "out", unpacked=tmp_path / "tiles")
    assert p["finished"] and p["job"] == "train"
    assert children[1] == [("full",), ("post_only",), ("no_dry",)]
    # find("train") must not mistake a run's folder for the whole training
    jobs = {
        f.parent.name: json.loads(f.read_text())["job"] for f in tmp_path.rglob("progress.json")
    }
    assert jobs == {"out": "train", "full": "full", "post_only": "post_only", "no_dry": "no_dry"}


@pytest.mark.parametrize(
    "code, progress, error",
    [
        (1, None, "post_only: exit code 1"),
        (1, {"finished": False}, "post_only: exit code 1"),
        (0, {"finished": False, "error": "projected 9 h"}, "post_only: projected 9 h"),
        (0, {"finished": False}, None),  # out of time: the next session just goes on
    ],
)
def test_launch_keeps_what_is_done_and_the_next_session_goes_on(
    children, tmp_path, code, progress, error
):
    plan, calls = children
    plan["post_only"] = code, progress
    one, two, three = (tmp_path / f"s{k}" for k in (1, 2, 3))
    for folder in (one, two, three):
        folder.mkdir()
    p = train.launch(one, unpacked=tmp_path / "tiles")
    assert not p["finished"] and calls == [("full",), ("post_only",)]
    assert (error in p["error"]) if error else "error" not in p

    # the second session dies before it writes anything: the checkpoint must still be passed on
    (one / "post_only").mkdir(exist_ok=True)
    (one / "post_only/checkpoint.pt").write_text("epoch 7")
    Session(one / "post_only", "post_only", elapsed0=0).write(finished=False)
    plan["post_only"] = 1, None
    calls.clear()
    p = train.launch(two, one, unpacked=tmp_path / "tiles")
    assert not p["finished"] and p["session"] == 2
    assert calls == [("post_only", str(one / "post_only"))]
    assert (two / "post_only/checkpoint.pt").read_text() == "epoch 7"

    plan.clear()
    calls.clear()
    p = train.launch(three, two, unpacked=tmp_path / "tiles")
    assert p["finished"] and p["session"] == 3
    assert calls == [("post_only", str(two / "post_only")), ("no_dry",)]


def test_follow_passes_the_output_on_and_stops_a_silent_process(capfd):
    assert train.follow([sys.executable, "-c", "print('epoch 1'); raise SystemExit(3)"]) == 3
    assert "epoch 1" in capfd.readouterr().out
    hang = "import time; print('epoch 1', flush=True); time.sleep(600)"
    assert train.follow([sys.executable, "-c", hang], silence=3) != 0
    out = capfd.readouterr().out
    assert "epoch 1" in out and "no output for 3 s" in out
    cmd = [sys.executable, "-c", "import os; print(os.environ['X'])"]
    assert train.follow(cmd, env={"X": "seen"}, tag="[m0] ") == 0
    assert "[m0] seen" in capfd.readouterr().out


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


# --- extra input channels (Task 2B.2)


def test_the_channels_of_a_run_follow_the_order_of_inputs_toml(tmp_path, monkeypatch):
    sweep_file(tmp_path, monkeypatch, '[runs.x]\naux = ["terrain", "stats"]\n[runs.y]\n')
    config = train.run_config("x")
    names = [c["name"] for c in config["channels"]]
    assert names == ["diff_vv", "diff_vh", "z_vv", "z_vh", "slope", "hand"]
    assert config["channels"][2] == {"name": "z_vv", "min": -5.0, "max": 5.0}
    assert "channels" not in train.run_config("y")
    sweep_file(tmp_path, monkeypatch, '[runs.x]\naux = ["ndvi"]\n')
    with pytest.raises(ValueError, match="ndvi"):
        train.run_config("x")


def test_aux_added_to_or_removed_from_a_started_run_is_an_error(tmp_path, monkeypatch):
    for before, after in (("", 'aux = ["stats"]'), ('aux = ["stats"]', "")):
        sweep_file(tmp_path, monkeypatch, f"[runs.x]\n{before}\n")
        config = train.run_config("x")
        config.pop("aux" if not before else "nothing", None)  # a run older than `aux`
        (tmp_path / "x").mkdir(exist_ok=True)
        (tmp_path / "x/config.json").write_text(json.dumps(config), "utf-8")
        train.stored_config("x", tmp_path)
        sweep_file(tmp_path, monkeypatch, f"[runs.x]\n{after}\n")
        with pytest.raises(ValueError, match="aux"):
            train.stored_config("x", tmp_path)


def test_the_a1_screen_is_the_i1_screen_with_another_backbone():
    assert train.run_config("a1_screen") == train.run_config("i1_screen") | {"arch": "cpubone_b1"}


def test_the_backbone_of_a_run_is_checked_and_cannot_change(tmp_path, monkeypatch):
    sweep_file(tmp_path, monkeypatch, '[runs.x]\narch = "vgg"\n')
    with pytest.raises(ValueError, match="vgg"):
        train.run_config("x")
    sweep_file(tmp_path, monkeypatch, "[runs.x]\n")
    config = train.run_config("x")
    config.pop("arch")  # a run older than `arch`
    (tmp_path / "x").mkdir()
    (tmp_path / "x/config.json").write_text(json.dumps(config), "utf-8")
    train.stored_config("x", tmp_path)
    sweep_file(tmp_path, monkeypatch, '[runs.x]\narch = "cpubone_b1"\n')
    with pytest.raises(ValueError, match="arch"):
        train.stored_config("x", tmp_path)


def test_a_run_with_another_backbone_trains_and_exports(folder, tmp_path, monkeypatch):
    sweep_file(tmp_path, monkeypatch, '[runs.x]\narch = "cpubone_b1"\ngpus = 1\n')
    p = train.main(tmp_path / "out", folder, run="x", epochs=1, **SMALL)
    assert p["finished"], p
    state = torch.load(tmp_path / "out/best.pt", weights_only=True)["model"]
    assert any(k.startswith("encoder.model.stages_") for k in state)


SLOPE = [{"name": "slope", "min": 0.0, "max": 30.0}]


def test_the_aux_crop_is_the_image_crop_and_the_first_four_channels_do_not_change():
    tile = np.random.default_rng(0).integers(1, 256, (5, 256, 256)).astype("uint8")
    aux = {"static": {"a": np.stack([tile[0], tile[3], tile[0]])}}  # "slope" copies post_vh
    plain, more = (
        train.Crops({"a": tile}, 64, per_tile=30, seed=0, noise=False, **extra)
        for extra in ({}, {"aux": aux, "channels": SLOPE})
    )
    for i in range(30):
        (x, y), (z, w) = plain[i], more[i]
        assert z.shape == (5, 64, 64) and torch.equal(z[:4], x) and torch.equal(w, y)
        db = x[3].numpy() * STD[1, 0, 0] + MEAN[1, 0, 0]
        np.testing.assert_allclose(z[4].numpy(), 4 * (db + 35) / 40 - 2, atol=1e-4)


def layer_folders(folder, without=()):
    """stats and static for every tile of data_folder; `without` are left out."""
    bands = {"stats": 4, "static": 3}
    for layer, k in bands.items():
        (folder / layer).mkdir()
        for split in ("train", "val", "dry_train"):
            tiles = {
                n: np.full((k, 1024, 1024), 100, "uint8")
                for n in data.stored_names(split, folder)
                if n not in without
            }
            data.write_split(split, tiles, folder / layer)


def test_a_run_with_aux_trains_exports_and_resumes(tmp_path, monkeypatch):
    sweep_file(tmp_path, monkeypatch, '[runs.x]\naux = ["stats", "cover"]\ngpus = 1\n')
    folder = data_folder(tmp_path / "data")
    layer_folders(folder)

    class OutOfTime(Session):
        def run_epochs(self, start, total, step):
            super().run_epochs(start, 1, step)
            return False

    train.main(tmp_path / "s1", folder, run="x", epochs=2, session_class=OutOfTime, **SMALL)
    p = train.main(tmp_path / "s2", folder, previous=tmp_path / "s1", run="x", epochs=2, **SMALL)
    assert p["finished"], p
    session = ort.InferenceSession(tmp_path / "s2/model-fp32.onnx")
    assert session.get_inputs()[0].shape[1:] == [4 + 9, 512, 512]
    env = json.loads((tmp_path / "s2/env.json").read_text())
    assert [c["name"] for c in env["settings"]["channels"]][3:5] == ["z_vh", "cropland"]
    assert env["missing"] == {"train": [], "dry_train": [], "val": []}


def test_tiles_without_a_layer_leave_all_three_splits(tmp_path, monkeypatch):
    sweep_file(tmp_path, monkeypatch, '[runs.x]\naux = ["terrain"]\n')
    folder = data_folder(tmp_path / "data", n_val=4)
    gone = [data.split_tiles("train", 2)[1], event_tiles("val", 4)[3]]
    gone += [next(iter(data._dry_passes().values())).names[0]]
    layer_folders(folder, without=gone)
    monkeypatch.setattr(train, "MAX_MISSING", dict.fromkeys(("train", "val", "dry_train"), 1.0))
    seen = []

    class Spy(train.Crops):
        def __init__(self, tiles, *args, **kwargs):
            seen.extend(tiles)
            super().__init__(tiles, *args, **kwargs)

    monkeypatch.setattr(train, "Crops", Spy)
    assert train.main(tmp_path / "out", folder, run="x", epochs=1, **SMALL)["finished"]
    assert seen == data.split_tiles("train", 1)
    env = json.loads((tmp_path / "out/env.json").read_text())
    assert env["missing"] == {"train": [gone[0]], "dry_train": [gone[2]], "val": [gone[1]]}
    assert (env["train_tiles"], env["dry_train_tiles"], env["val_tiles"]) == (1, 0, 3)
    assert gone[1] not in json.loads((tmp_path / "out/val_per_tile.json").read_text())


@pytest.mark.parametrize("group", ["terrain", "stats"])
def test_more_missing_than_the_limit_stops_the_run(tmp_path, monkeypatch, group):
    sweep_file(tmp_path, monkeypatch, f'[runs.x]\naux = ["{group}"]\n')
    monkeypatch.setattr(train, "loss_fn", no_training)
    folder = data_folder(tmp_path / "data")  # no layer at all: every tile is missing
    with pytest.raises(RuntimeError, match="100% of train"):
        train.main(tmp_path / "out", folder, run="x", epochs=1, **SMALL)


def test_only_the_statistics_may_miss_5_percent_of_train():
    assert train.limit("stats", "train") == 0.05  # ADR 0015
    assert [train.limit("static", s) for s in ("train", "val", "dry_train")] == [0.02, 0.1, 0.02]
    assert train.limit("stats", "val") == 0.1


def test_post_only_takes_no_extra_channel():
    with pytest.raises(ValueError, match="post"):
        train.build_model(None, pre=False, channels=5)
