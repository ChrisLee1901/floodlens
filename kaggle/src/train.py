"""Train the probe model: U-Net ResNet18, 4 channels (pre VV, VH, post VV, VH), 3 classes.

Checkpoint after every epoch; a session that runs out of time is continued by the next one.
"""

import csv
import json
import math
import os
import platform
import time
from importlib.metadata import version
from pathlib import Path

import matplotlib
import numpy as np
import segmentation_models_pytorch as smp
import torch
from session import COMMIT, Session, find, need, work_dir
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

import data
from floodlens.infer import WINDOW, classify
from floodlens.metrics import confusion, flood_iou
from floodlens.postprocess import load_config
from floodlens.preprocess import dequantize, make_input

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

EPOCHS = 60
PER_TILE = 4  # random crops per tile and epoch
BATCH = 16
LR = 1e-3
SEED = 0
# a guard for the weekly quota, not a verdict on the model (ADR 0004): speed the run up or raise
# this, push, and the next run goes on from the checkpoint
MAX_GPU_HOURS = 3.7  # 3.92 h are left of the 6 h cap of Phase 0
MIN_VALID = 0.10  # redraw a crop with less valid label than this (ADR 0002)
PINNED = {"segmentation-models-pytorch": "0.6.0", "timm": "1.0.32"}


class OverBudget(Exception):
    """The run would use more GPU time than MAX_GPU_HOURS."""


def projected_hours(history: list[dict], epochs: int) -> float:
    """Whole run: the epochs done, and the rest at the pace of the last one."""
    seconds = [h["seconds"] for h in history]
    return (sum(seconds) + (epochs - len(seconds)) * seconds[-1]) / 3600


class Crops(Dataset):
    """Random crops with flips and quarter turns; a crop depends only on (seed, epoch, index)."""

    def __init__(self, tiles: dict[str, np.ndarray], size: int, per_tile: int, seed: int):
        self.tiles = list(tiles.values())
        self.size, self.per_tile, self.seed, self.epoch = size, per_tile, seed, 0

    def __len__(self) -> int:
        return len(self.tiles) * self.per_tile

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng([self.seed, self.epoch, index])
        tile = self.tiles[index % len(self.tiles)]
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
        linear = dequantize(crop[:4])
        x = make_input(linear[:2], linear[2:])
        return torch.from_numpy(x), torch.from_numpy(crop[4].astype("int64"))


def build_model(weights: str | None) -> torch.nn.Module:
    return smp.Unet("resnet18", encoder_weights=weights, in_channels=4, classes=3)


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
    linear = dequantize(tile[:4])
    parts = np.concatenate([make_input(linear[:2], linear[2:]), tile[4:5]])
    cuts = [parts[:, i : i + WINDOW, j : j + WINDOW] for i in (0, WINDOW) for j in (0, WINDOW)]
    stacked = np.stack(cuts)
    return torch.from_numpy(stacked[:, :4]), stacked[:, 4].astype("uint8")


@torch.no_grad()
def _predict(model: torch.nn.Module, x: torch.Tensor, device: torch.device) -> np.ndarray:
    with torch.autocast(device.type, enabled=device.type == "cuda"):
        prob = model(x.to(device)).float().softmax(1)
    return classify(prob.transpose(0, 1), load_config()["flood_threshold"]).cpu().numpy()


def validate(
    model: torch.nn.Module, tiles: dict[str, np.ndarray], device: torch.device
) -> np.ndarray:
    """Pooled confusion matrix over all four quarters of every tile."""
    model.eval()
    total = np.zeros((4, 4), "int64")
    for tile in tiles.values():
        x, label = _quarters(tile)
        total += confusion(_predict(model, x, device), label)
    return total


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
    right.plot(epochs, [h["val_flood_iou"] for h in history])
    right.set(xlabel="epoch", title="Flood IoU on val", ylim=(0, 1))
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
    epochs: int = EPOCHS,
    weights: str | None = "imagenet",
    per_tile: int = PER_TILE,
    batch: int = BATCH,
    workers: int = 4,
    crop: int = WINDOW,
    session_class: type[Session] = Session,
    max_hours: float | None = None,
) -> dict:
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
    dry_tiles = data.load_split("dry_train", tiles_dir)
    train_tiles |= dry_tiles  # ADR 0011: the same arrays, not a copy
    print(
        f"{len(train_tiles)} train tiles ({len(dry_tiles)} dry_train), {len(val_tiles)} val tiles"
    )
    crops = Crops(train_tiles, crop, per_tile, SEED)

    # shortcut: one GPU of the two; use DDP when an epoch gets too slow (Phase 2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if max_hours is None:
        max_hours = MAX_GPU_HOURS if device.type == "cuda" else math.inf
    torch.manual_seed(SEED)
    checkpoint = next(previous.glob("checkpoint.pt"), None) if previous else None
    model = build_model(None if checkpoint else weights).to(device)
    opt = torch.optim.AdamW(model.parameters(), LR, weight_decay=1e-2)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")  # pyright: ignore
    history: list[dict] = []
    if checkpoint:
        saved = torch.load(checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        scaler.load_state_dict(saved["scaler"])
        history = saved["history"]
        (work / "best.pt").write_bytes(checkpoint.with_name("best.pt").read_bytes())
        print(f"resuming after epoch {len(history)}")

    first = len(history)

    def step(epoch: int) -> None:
        began = time.monotonic()
        crops.epoch = epoch
        order = torch.Generator().manual_seed(SEED + epoch)  # the same order after a resume
        loader = DataLoader(
            crops, batch, shuffle=True, generator=order, num_workers=workers, drop_last=True
        )
        lr = LR * (1 + math.cos(math.pi * epoch / epochs)) / 2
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
            losses.append(loss.detach())
        score = flood_iou(validate(model, val_tiles, device)) or 0.0
        best = max((h["val_flood_iou"] for h in history), default=-1.0)
        history.append(
            {
                "epoch": epoch + 1,
                "loss": round(torch.stack(losses).mean().item(), 5),
                "val_flood_iou": round(score, 5),
                "lr": round(lr, 7),
                "seconds": round(time.monotonic() - began, 1),
            }
        )
        print(" | ".join(f"{k} {v}" for k, v in history[-1].items()), flush=True)
        if history[-1]["val_flood_iou"] > best:
            _save(work / "best.pt", {"model": model.state_dict(), "epoch": epoch + 1})
        state = {"model": model.state_dict(), "opt": opt.state_dict()}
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
        session.run_epochs(first, epochs, step)
    except OverBudget as e:
        print(f"STOPPED: {e}", flush=True)
        session.write(finished=False, epoch=len(history), error=str(e))
        return json.loads((work / "progress.json").read_text("utf-8"))

    env |= {
        "train_tiles": len(train_tiles),
        "dry_train_tiles": len(dry_tiles),
        "val_tiles": len(val_tiles),
        "epochs": len(history),
        "gpu_hours_this_session": round(session.elapsed() / 3600, 3),
        "settings": {"batch": batch, "crop": crop, "crops_per_tile": per_tile, "lr": LR},
        "seed": SEED,
        "weights": weights,
    }
    (work / "env.json").write_text(json.dumps(env, indent=1), "utf-8")
    model.load_state_dict(torch.load(work / "best.pt", weights_only=True)["model"])
    _curves(work, history)
    _samples(work, model, val_tiles, device)
    return json.loads((work / "progress.json").read_text("utf-8"))


if __name__ == "__main__":
    main()
