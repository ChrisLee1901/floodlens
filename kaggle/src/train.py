"""Train one run of configs/train.toml: U-Net ResNet18, 4 channels (pre VV, VH, post VV, VH),
3 classes. The moving average of the weights is scored by val_macro, kept and exported to ONNX.

Checkpoint after every epoch; a session that runs out of time is continued by the next one.
"""

import csv
import hashlib
import json
import math
import os
import platform
import time
import tomllib
import traceback
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import matplotlib
import numpy as np
import segmentation_models_pytorch as smp
import torch
from export import check_gap, export
from session import COMMIT, Session, find, need, work_dir
from torch.nn import functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader, Dataset

import data
from floodlens.infer import WINDOW
from floodlens.metrics import confusion, flood_iou, macro_flood_iou
from floodlens.preprocess import STD, dequantize, make_input

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

CONFIG = Path("configs/train.toml")
SEED = 0
# a guard for the weekly quota, not a verdict on the model (ADR 0004): speed the run up or raise
# this, push, and the next run goes on from the checkpoint
MAX_GPU_HOURS = 4.0  # per run: 12 h of Phase 2 over three runs
MIN_VALID = 0.10  # redraw a crop with less valid label than this (ADR 0002)
SHIFT_DB = 1.0  # one offset per date, uniform
SPECKLE_DB = 1.0  # sd, in half of the crops; the tiles already carry speckle
PINNED = {"segmentation-models-pytorch": "0.6.0", "timm": "1.0.32"}
# the normalised value of every code, VV row and VH row: the one preprocessing, done 256 times
_codes = dequantize(np.tile(np.arange(256, dtype="uint8"), (2, 1, 1)))
_LUT = make_input(_codes, _codes)[:2, 0]


class OverBudget(Exception):
    """The run would use more GPU time than MAX_GPU_HOURS."""


def projected_hours(history: list[dict], epochs: int) -> float:
    """Whole run: the epochs done, and the rest at the pace of the last one."""
    seconds = [h["seconds"] for h in history]
    return (sum(seconds) + (epochs - len(seconds)) * seconds[-1]) / 3600


def _normalised(codes: np.ndarray) -> np.ndarray:
    """make_input(dequantize(codes)) of (4, H, W) codes, five times as fast."""
    return np.stack([_LUT[c % 2][codes[c]] for c in range(4)])


def tile_weights(groups: list[str], shares: dict[str, float]) -> np.ndarray:
    """The chance of each tile per draw: a group's share, spread over its tiles."""
    count = Counter(groups)
    weights = np.array([shares[g] / count[g] for g in groups])
    return weights / weights.sum()


class Crops(Dataset):
    """Random crops with flips and quarter turns; a crop depends only on (seed, epoch, index).

    With `weights` the tiles of an epoch are drawn with replacement, else taken in turn.
    `noise` shifts each date and adds speckle: for training, not for calibration.
    """

    def __init__(
        self,
        tiles: dict[str, np.ndarray],
        size: int,
        per_tile: int,
        seed: int,
        weights: np.ndarray | None = None,
        noise: bool = True,
    ):
        self.tiles = list(tiles.values())
        self.size, self.per_tile, self.seed = size, per_tile, seed
        self.weights, self.noise = weights, noise
        self.epoch = 0

    @property
    def epoch(self) -> int:
        return self._epoch

    @epoch.setter
    def epoch(self, value: int) -> None:
        self._epoch = value
        n = len(self.tiles)
        if self.weights is None:
            self.order = np.arange(len(self)) % n
        else:  # len(self) is no crop's index, so this stream is no crop's stream
            rng = np.random.default_rng([self.seed, value, len(self)])
            self.order = rng.choice(n, len(self), p=self.weights)

    def __len__(self) -> int:
        return len(self.tiles) * self.per_tile

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng([self.seed, self.epoch, index])
        tile = self.tiles[self.order[index]]
        crop, share = tile, -1.0
        for _ in range(20):  # keep the best draw if none is good enough
            i, j = rng.integers(0, np.array(tile.shape[1:]) - self.size + 1)
            draw = tile[:, i : i + self.size, j : j + self.size]
            valid = float((draw[4] != data.IGNORE).mean())
            if valid > share:
                crop, share = draw, valid
            if share >= MIN_VALID:
                break
        crop = np.rot90(crop, rng.integers(4), axes=(1, 2))
        if rng.random() < 0.5:
            crop = crop[:, :, ::-1]
        x = _normalised(crop[:4])
        if self.noise:
            shift = rng.uniform(-SHIFT_DB, SHIFT_DB, 2).astype("float32")
            add = np.broadcast_to(shift.repeat(2)[:, None, None], x.shape)
            if rng.random() < 0.5:
                add = add + SPECKLE_DB * rng.standard_normal(x.shape, dtype="float32")
            std = np.tile(STD, (2, 1, 1))
            lo, hi = (np.tile(_LUT[:, k], 2)[:, None, None] for k in (1, 255))  # DB_RANGE
            x = np.where(crop[:4] > 0, np.clip(x + add / std, lo, hi), x)  # no data stays 0
        return torch.from_numpy(x), torch.from_numpy(crop[4].astype("int64"))


class PostOnly(smp.Unet):
    """Blind to the "before" image; it takes 4 channels, so it exports and runs as the rest."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x * x.new_tensor([0, 0, 1, 1]).view(1, 4, 1, 1)
        return super().forward(x)  # pyright: ignore[reportReturnType]


def build_model(weights: str | None, pre: bool = True) -> torch.nn.Module:
    model = smp.Unet if pre else PostOnly
    return model("resnet18", encoder_weights=weights, in_channels=4, classes=3)


def loss_fn(logits: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
    """Cross-entropy + Dice over the classes present; 255 counts for neither."""
    logits = logits.float()
    valid = label != data.IGNORE
    ce = F.cross_entropy(logits, label, ignore_index=data.IGNORE, reduction="sum")
    ce = ce / valid.sum().clamp(min=1)  # "mean" is NaN when nothing is labelled
    prob = logits.softmax(1) * valid[:, None]
    truth = F.one_hot(label * valid, 3).permute(0, 3, 1, 2) * valid[:, None]
    hit, size = (prob * truth).sum((0, 2, 3)), (prob + truth).sum((0, 2, 3))
    present = truth.sum((0, 2, 3)) > 0
    dice = (1 - (2 * hit + 1) / (size + 1)) * present
    return ce + dice.sum() / present.sum().clamp(min=1)


def _quarters(tile: np.ndarray) -> tuple[torch.Tensor, np.ndarray]:
    """((4, 4, 512, 512) input, (4, 512, 512) label) of a 1024 tile."""
    parts = np.concatenate([_normalised(tile[:4]), tile[4:5]])
    cuts = [parts[:, i : i + WINDOW, j : j + WINDOW] for i in (0, WINDOW) for j in (0, WINDOW)]
    stacked = np.stack(cuts)
    return torch.from_numpy(stacked[:, :4]), stacked[:, 4].astype("uint8")


@torch.no_grad()
def _predict(model: torch.nn.Module, x: torch.Tensor, device: torch.device) -> np.ndarray:
    with torch.autocast(device.type, enabled=device.type == "cuda"):
        logits = model(x.to(device))
    return logits.argmax(1).cpu().numpy()  # raw: the live rule's threshold comes later


def validate(
    model: torch.nn.Module, tiles: dict[str, np.ndarray], device: torch.device
) -> dict[str, np.ndarray]:
    """{tile: 4x4 confusion matrix} over all four quarters of every tile."""
    model.eval()
    out = {}
    for name, tile in tiles.items():
        x, label = _quarters(tile)
        out[name] = confusion(_predict(model, x, device), label)
    return out


def scores(per_tile: dict[str, np.ndarray]) -> tuple[float, float]:
    """(val_macro, flood IoU pooled over all tiles); the event is the first part of a tile name."""
    events: dict[str, list[np.ndarray]] = {}
    for name, c in per_tile.items():
        events.setdefault(name.split("-")[0], []).append(c)
    macro = macro_flood_iou({e: np.stack(c) for e, c in events.items()})
    if math.isnan(macro):  # no epoch would beat another, and best.pt would never be written
        raise RuntimeError("val_macro is NaN: no event of val has enough tiles and flood pixels")
    return macro, flood_iou(np.stack(list(per_tile.values())).sum(axis=0)) or 0.0


def _save(path: Path, state: dict) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def _write_metrics(work: Path, history: list[dict]) -> None:
    with (work / "metrics.csv").open("w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, history[0], lineterminator="\n")
        out.writeheader()
        out.writerows(history)


def _curves(work: Path, history: list[dict]) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    epochs = [h["epoch"] for h in history]
    left.plot(epochs, [h["loss"] for h in history])
    left.set(xlabel="epoch", title="Training loss (cross-entropy + Dice)")
    right.plot(epochs, [h["val_macro"] for h in history], label="mean over events (val_macro)")
    right.plot(epochs, [h["val_flood_iou"] for h in history], label="all pixels pooled")
    right.set(xlabel="epoch", title="Flood IoU on val", ylim=(0, 1))
    right.legend()
    fig.savefig(work / "curves.png", dpi=120)
    plt.close(fig)


def _samples(work: Path, model: torch.nn.Module, tiles: dict, device: torch.device) -> None:
    """First quarter-tiles of val that contain flood: images, label and prediction."""
    model.eval()
    flooded = [(n, t) for n, t in tiles.items() if (t[4] == 2).any()][:4]
    flooded = flooded or list(tiles.items())[:1]
    fig, axes = plt.subplots(
        len(flooded), 4, figsize=(12, 3 * len(flooded)), squeeze=False, layout="constrained"
    )
    colours = ListedColormap(["#e8e8e8", "#1f5fa8", "#d1495b", "#ffffff"])  # last: not labelled
    for row, (name, tile) in zip(axes, flooded, strict=True):
        x, label = _quarters(tile)
        q = int((label == 2).sum((1, 2)).argmax())
        pred = _predict(model, x[q : q + 1], device)[0]
        truth = np.where(label[q] == data.IGNORE, 3, label[q])
        for ax, image, title in zip(
            row,
            (x[q, 1], x[q, 3], truth, pred),
            (f"{name}: VH before", "VH after", "label", "prediction"),
            strict=True,
        ):
            if title.startswith(("label", "pred")):
                ax.imshow(image, cmap=colours, vmin=0, vmax=3, interpolation="nearest")
            else:
                ax.imshow(image, cmap="gray", vmin=-2.5, vmax=2)
            ax.set_title(title, fontsize=9)
            ax.axis("off")
    fig.suptitle("grey: background, blue: permanent water, red: flood, white: not labelled")
    fig.savefig(work / "samples.png", dpi=110)
    plt.close(fig)


def environment() -> dict:
    names = ("torch", "torchvision", "numpy", "rasterio", "onnx", "onnxruntime", *PINNED)
    packages = {n: version(n) for n in names}
    if wrong := {n: packages[n] for n, want in PINNED.items() if packages[n] != want}:
        raise RuntimeError(f"wrong package versions: {wrong}, need {PINNED}")
    gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    return {
        "commit": COMMIT,
        "python": platform.python_version(),
        "packages": packages,
        "gpu": gpus,
        "cpus": os.cpu_count(),
    }


def main(
    work: Path | None = None,
    tiles_dir: Path | None = None,
    previous: Path | None = None,
    run: str = "full",
    epochs: int | None = None,
    weights: str | None = "imagenet",
    per_tile: int | None = None,
    batch: int | None = None,
    workers: int = 4,
    crop: int = WINDOW,
    session_class: type[Session] = Session,
    max_hours: float | None = None,
) -> dict:
    config = tomllib.loads(CONFIG.read_text("utf-8"))
    flags = config["runs"][run]
    epochs = int(epochs or config["epochs"])
    per_tile, batch = int(per_tile or config["per_tile"]), int(batch or config["batch"])
    env = environment()
    print(json.dumps(env, indent=1))
    work = work or work_dir("train")
    work.mkdir(parents=True, exist_ok=True)
    tiles_dir = tiles_dir or need("data")
    previous = previous or find("train")
    number = 1
    if previous:
        number += json.loads((previous / "progress.json").read_text("utf-8"))["session"]
    session = session_class(work, "train", number=number)

    train_tiles, val_tiles = (data.load_split(s, tiles_dir) for s in ("train", "val"))
    dry_tiles = data.load_split("dry_train", tiles_dir) if flags["dry"] else {}
    train_tiles |= dry_tiles  # ADR 0011: the same arrays, not a copy
    # val_macro is NaN or not by the labels alone: fail here, not after an epoch
    scores({n: confusion(t[4], t[4]) for n, t in val_tiles.items()})
    groups = [
        "dry" if n in dry_tiles else "flood" if (t[4] == 2).any() else "no_flood"
        for n, t in train_tiles.items()
    ]
    print(f"run {run}: train tiles {dict(Counter(groups))}, {len(val_tiles)} val tiles")
    crops = Crops(train_tiles, crop, per_tile, SEED, tile_weights(groups, config["shares"]))

    # shortcut: one GPU of the two; use DDP when an epoch gets too slow (Phase 2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if max_hours is None:
        max_hours = MAX_GPU_HOURS if device.type == "cuda" else math.inf
    torch.manual_seed(SEED)
    checkpoint = next(previous.glob("checkpoint.pt"), None) if previous else None
    model = build_model(None if checkpoint else weights, flags["pre"]).to(device)
    average = get_ema_multi_avg_fn(config["ema"])
    ema = AveragedModel(model, multi_avg_fn=average, use_buffers=True)
    opt = torch.optim.AdamW(model.parameters(), config["lr"], weight_decay=1e-2)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")  # pyright: ignore
    history: list[dict] = []
    if checkpoint:
        saved = torch.load(checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(saved["model"])
        ema.load_state_dict(saved["ema"])
        opt.load_state_dict(saved["opt"])
        scaler.load_state_dict(saved["scaler"])
        history = saved["history"]
        # all of them: this session may train no epoch, and the next one resumes from here
        for name in ("checkpoint.pt", "best.pt", "val_per_tile.json"):
            (work / name).write_bytes(checkpoint.with_name(name).read_bytes())
        _write_metrics(work, history)
        print(f"resuming after epoch {len(history)}")

    first = len(history)

    def step(epoch: int) -> None:
        began = time.monotonic()
        crops.epoch = epoch
        # not shuffled: the draws are random already, and the same after a resume
        loader = DataLoader(crops, batch, num_workers=workers, drop_last=True)
        lr = config["lr"] * (1 + math.cos(math.pi * epoch / epochs)) / 2
        for group in opt.param_groups:
            group["lr"] = lr
        model.train()
        losses = []
        for x, y in loader:
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                logits = model(x.to(device))
            loss = loss_fn(logits, y.to(device))
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            ema.update_parameters(model)
            losses.append(loss.detach())
        per_tile_val = validate(ema.module, val_tiles, device)
        macro, pooled = scores(per_tile_val)
        best = max((h["val_macro"] for h in history), default=-1.0)
        history.append(
            {
                "epoch": epoch + 1,
                "loss": round(torch.stack(losses).mean().item(), 5),
                "val_macro": round(macro, 5),
                "val_flood_iou": round(pooled, 5),
                "lr": round(lr, 7),
                "seconds": round(time.monotonic() - began, 1),
            }
        )
        print(" | ".join(f"{k} {v}" for k, v in history[-1].items()), flush=True)
        if history[-1]["val_macro"] > best:
            _save(work / "best.pt", {"model": ema.module.state_dict(), "epoch": epoch + 1})
            counts = {n: c.tolist() for n, c in per_tile_val.items()}
            (work / "val_per_tile.json").write_text(json.dumps(counts), "utf-8")
        state = {"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict()}
        state |= {"scaler": scaler.state_dict(), "history": history}
        _save(work / "checkpoint.pt", state)
        _write_metrics(work, history)
        if epoch == first:  # the checkpoint is saved, so stopping here loses nothing
            hours = projected_hours(history, epochs)
            print(f"projected total: {hours:.2f} h for {epochs} epochs", flush=True)
            if hours > max_hours:
                raise OverBudget(
                    f"projected {hours:.2f} h is over {max_hours} h: make an epoch faster or raise "
                    "MAX_GPU_HOURS in kaggle/src/train.py, push, and run again to resume"
                )

    try:
        done = session.run_epochs(first, epochs, step)
    except OverBudget as e:
        print(f"STOPPED: {e}", flush=True)
        session.write(finished=False, epoch=len(history), error=str(e))
        return json.loads((work / "progress.json").read_text("utf-8"))

    # finished only once the export is there: run_epochs has said True after the last epoch
    session.write(finished=False, epoch=len(history))
    try:
        model.load_state_dict(torch.load(work / "best.pt", weights_only=True)["model"])
        _curves(work, history)
        _samples(work, model, val_tiles, device)
        fp32 = export(model, work / "model-fp32.onnx")  # moves the model to the CPU
        gap = check_gap(model, fp32, _quarters(next(iter(val_tiles.values())))[0][:1].numpy())
        env |= {
            "run": run,
            "train_tiles": len(train_tiles),
            "dry_train_tiles": len(dry_tiles),
            "val_tiles": len(val_tiles),
            "splits_sha256": hashlib.sha256(data.SPLITS.read_bytes()).hexdigest(),
            "epochs": len(history),
            "gpu_hours_this_session": round(session.elapsed() / 3600, 3),
            "settings": {"batch": batch, "crop": crop, "crops_per_tile": per_tile}
            | {k: config[k] for k in ("lr", "ema", "shares")},
            "seed": SEED,
            "weights": weights,
            "onnx_vs_torch_max_logit_gap": gap,
        }
        (work / "env.json").write_text(json.dumps(env, indent=1), "utf-8")
    except Exception as e:  # returning keeps the output, so only this part is run again
        traceback.print_exc()
        session.write(finished=False, epoch=len(history), error=f"{type(e).__name__}: {e}")
    else:
        session.write(finished=done, epoch=len(history))
    return json.loads((work / "progress.json").read_text("utf-8"))


if __name__ == "__main__":
    main()
