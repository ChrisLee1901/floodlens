"""Train the runs of configs/train.toml and configs/sweep.toml: a U-Net on the backbone a run's
`arch` names (models.py, ResNet18 unless set), 4 channels (pre VV, VH, post VV, VH) plus those its
`aux` names, 3 classes. After the last epoch the moving average of the weights is scored by
val_macro, kept and exported to ONNX (the teacher of Task 2B.5: scored with rotations instead).

Checkpoint after every epoch; a session that runs out of time is continued by the next one.
The train notebook runs launch() (train.toml), the sweep notebook kaggle/src/sweep.py; both train a
run in its own folder, by starting this file once per GPU (start, then main).
"""

import contextlib
import csv
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
import traceback
from collections import Counter
from functools import partial
from importlib.metadata import version
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.distributed as dist
from export import check_gap, export
from session import COMMIT, Session, find, need, session_age, work_dir
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader, Dataset

import data
import models
from floodlens.infer import WINDOW
from floodlens.metrics import confusion, flood_iou, macro_flood_iou
from floodlens.preprocess import LAYER, ROWS, STD, aux_channels, dequantize, make_input

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

CONFIG = Path("configs/train.toml")
SWEEP = Path("configs/sweep.toml")
INPUTS = Path("configs/inputs.toml")
# share of a split's tiles that may lack a layer; above it the idea is dropped (Task 2B.2)
MAX_MISSING = {"train": 0.02, "val": 0.10, "dry_train": 0.02}
MAX_MISSING_OF = {("stats", "train"): 0.05}  # ADR 0015
# what a run may set beside the keys of configs/train.toml; the defaults are v1
DEFAULTS = {"pre": True, "dry": True, "aux": [], "arch": "resnet18", "tiles": 3000, "gpus": 2}
# Task 2B.4. hard: at most this share of every batch goes to the tiles with false alarms (E2);
# mix_pre: the "before" image is GEOID's or one of two other passes (E3); dice: False, CE only (E4)
DEFAULTS |= {"hard": 0.0, "mix_pre": False, "dice": True}
# Task 2B.5. encoder_lr: the encoder's learning rate over that of the rest; clip: largest gradient
# norm, 0 for none; warmup: epochs over which the learning rate rises to the cosine
DEFAULTS |= {"encoder_lr": 1.0, "clip": 0.0, "warmup": 0}
RESCORE = 5  # epochs between two looks at which training tiles have false alarms
SEED = 0
# a guard for the weekly quota, not a verdict on the model (ADR 0004): speed the run up or raise
# this, push, and the next run goes on from the checkpoint
MAX_GPU_HOURS = 4.0  # per run: 12 h of Phase 2 over three runs
SILENCE = 30 * 60  # seconds without a line of output: hung, an epoch takes a few minutes
MIN_VALID = 0.10  # redraw a crop with less valid label than this (ADR 0002)
SHIFT_DB = 1.0  # one offset per date, uniform
MIN_COVER = 0.9  # of a crop's labelled pixels that another "before" pass must have
SPECKLE_DB = 1.0  # sd, in half of the crops; the tiles already carry speckle
PINNED = {"segmentation-models-pytorch": "0.6.0", "timm": "1.0.32"}
# the normalised value of every code, VV row and VH row: the one preprocessing, done 256 times
_codes = dequantize(np.tile(np.arange(256, dtype="uint8"), (2, 1, 1)))
_LUT = make_input(_codes, _codes)[:2, 0]


class OverBudget(Exception):
    """The run would use more GPU time than MAX_GPU_HOURS."""


class Diverged(Exception):
    """The loss is NaN or infinite: more epochs cannot repair the weights."""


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
    `aux` is {layer: {tile: array}}, cut as the tile is; `channels` are appended from it.
    Once `chance` (per tile) is set, `hard` of every `batch` is drawn by it from the next epoch on.
    `passes` is {tile: (4, H, W) near and far codes}: each crop takes its "before" image from
    GEOID's or one of these; what that pass did not see is not labelled.
    """

    def __init__(
        self,
        tiles: dict[str, np.ndarray],
        size: int,
        per_tile: int,
        seed: int,
        weights: np.ndarray | None = None,
        noise: bool = True,
        aux: dict[str, dict[str, np.ndarray]] | None = None,
        channels: list[dict] | tuple = (),
        hard: float = 0.0,
        batch: int = 16,
        passes: dict[str, np.ndarray] | None = None,
    ):
        self.names, self.tiles = list(tiles), list(tiles.values())
        self.aux, self.channels = aux or {}, list(channels)
        self.size, self.per_tile, self.seed = size, per_tile, seed
        self.weights, self.noise = weights, noise
        self.hard, self.batch, self.passes = hard, batch, passes
        self.chance: np.ndarray | None = None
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
            if self.chance is not None:  # the first of each batch, so every rank gets its part
                first = np.arange(len(self)) % self.batch < int(self.hard * self.batch)
                self.order[first] = rng.choice(n, first.sum(), p=self.chance)

    def __len__(self) -> int:
        return len(self.tiles) * self.per_tile

    def _other_before(self, crop: np.ndarray, near_far: np.ndarray, index: int) -> np.ndarray:
        """The crop with a "before" image drawn from its own and the passes that cover it."""
        labelled = crop[4] != data.IGNORE
        fit = [crop[:2]]
        for other in (near_far[:2], near_far[2:]):
            if (other > 0).all(axis=0)[labelled].mean() >= MIN_COVER:
                fit.append(other)
        # a stream of its own: crop, turn and noise stay those of a run without mixing
        pick = np.random.default_rng([self.seed, self.epoch, index, 1]).integers(len(fit))
        if pick == 0:
            return crop
        label = np.where((fit[pick] > 0).all(axis=0), crop[4], data.IGNORE).astype("uint8")
        return np.concatenate([fit[pick], crop[2:4], label[None]])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng([self.seed, self.epoch, index])
        tile = self.tiles[self.order[index]]
        crop, share, at = tile, -1.0, (0, 0)
        for _ in range(20):  # keep the best draw if none is good enough
            i, j = rng.integers(0, np.array(tile.shape[1:]) - self.size + 1)
            draw = tile[:, i : i + self.size, j : j + self.size]
            valid = float((draw[4] != data.IGNORE).mean())
            if valid > share:
                crop, share, at = draw, valid, (i, j)
            if share >= MIN_VALID:
                break
        name, (i, j) = self.names[self.order[index]], at
        window = (slice(None), slice(i, i + self.size), slice(j, j + self.size))
        if self.passes:
            crop = self._other_before(crop, self.passes[name][window], index)
        turns = rng.integers(4)
        flip = rng.random() < 0.5

        def turned(a: np.ndarray) -> np.ndarray:
            a = np.rot90(a, turns, axes=(1, 2))
            return a[:, :, ::-1] if flip else a

        crop = turned(crop)
        x = np.empty((4 + len(self.channels), self.size, self.size), "float32")
        shift, speckle = np.zeros(2, "float32"), None
        if self.noise:
            shift = rng.uniform(-SHIFT_DB, SHIFT_DB, 2).astype("float32")
            if rng.random() < 0.5:
                speckle = rng.standard_normal((4, self.size, self.size), dtype="float32")
        for c in range(4):
            lut, std = _LUT[c % 2], STD[c % 2, 0, 0]
            for top in range(0, self.size, ROWS):
                rows = slice(top, top + ROWS)
                codes, value = crop[c, rows], x[c, rows]
                lut.take(codes, out=value, mode="clip")
                if self.noise:
                    add = shift[c // 2]
                    if speckle is not None:
                        add = add + SPECKLE_DB * speckle[c, rows]
                    value += add / std
                    np.clip(value, lut[1], lut[255], out=value)  # DB_RANGE
                    np.copyto(value, 0, where=codes == 0)  # no data stays 0
        if self.channels:  # after the noise: the differences follow the image the model sees
            layers = {k: turned(v[name][window]) for k, v in self.aux.items()}
            aux_channels(x, layers, self.channels, out=x[4:])
        return torch.from_numpy(x), torch.from_numpy(crop[4].astype("int64"))


def batches(crops: Crops, batch: int, workers: int, rank: int = 0, world: int = 1) -> DataLoader:
    """This rank's part of every batch; the ranks' parts make up the batches of one process.

    Not shuffled: the draws are random already, and the same after a resume.
    """
    size = len(crops) // batch * batch  # whole batches, so that every rank has as many
    return DataLoader(
        crops,
        batch // world,
        sampler=range(rank, size, world),
        num_workers=workers,
        # a forked worker shares the tiles, any other kind would be sent a copy of them all
        multiprocessing_context="fork" if workers else None,
    )


def _agreed(value: float) -> float:
    """Rank 0's value on every rank. All of them must make the call, or the others wait."""
    if not dist.is_initialized():
        return value
    box = [value]
    dist.broadcast_object_list(box)
    return box[0]


def _gathered(value: Any) -> list[Any]:
    """The value of every rank, on every rank."""
    if not dist.is_initialized():
        return [value]
    out: list[Any] = [None] * dist.get_world_size()
    dist.all_gather_object(out, value)
    return out


class PostOnly(smp.Unet):
    """Blind to the "before" image; it takes 4 channels, so it exports and runs as the rest."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x * x.new_tensor([0, 0, 1, 1]).view(1, 4, 1, 1)
        return super().forward(x)  # pyright: ignore[reportReturnType]


def build_model(
    weights: str | None, pre: bool = True, channels: int = 4, arch: str = "resnet18"
) -> torch.nn.Module:
    if not pre and channels != 4:
        raise ValueError("a post-only model takes the 4 radar channels only")
    return models.build(arch, weights, channels, smp.Unet if pre else PostOnly)


def loss_fn(logits: torch.Tensor, label: torch.Tensor, dice: bool = True) -> torch.Tensor:
    """Cross-entropy + Dice over the classes present; 255 counts for neither."""
    logits = logits.float()
    valid = label != data.IGNORE
    ce = F.cross_entropy(logits, label, ignore_index=data.IGNORE, reduction="sum")
    ce = ce / valid.sum().clamp(min=1)  # "mean" is NaN when nothing is labelled
    if not dice:
        return ce
    prob = logits.softmax(1) * valid[:, None]
    truth = F.one_hot(label * valid, 3).permute(0, 3, 1, 2) * valid[:, None]
    hit, size = (prob * truth).sum((0, 2, 3)), (prob + truth).sum((0, 2, 3))
    present = truth.sum((0, 2, 3)) > 0
    overlap = (1 - (2 * hit + 1) / (size + 1)) * present
    return ce + overlap.sum() / present.sum().clamp(min=1)


def _quarters(
    tile: np.ndarray,
    name: str = "",
    aux: dict[str, dict[str, np.ndarray]] | None = None,
    channels: list[dict] | tuple = (),
) -> tuple[torch.Tensor, np.ndarray]:
    """((4, 4+K, 512, 512) input, (4, 512, 512) label) of the 1024 tile `name`."""
    x = _normalised(tile[:4])
    if channels:
        layers = {k: v[name] for k, v in (aux or {}).items()}
        x = np.concatenate([x, aux_channels(x, layers, list(channels))])
    parts = np.concatenate([x, tile[4:5]])
    cuts = [parts[:, i : i + WINDOW, j : j + WINDOW] for i in (0, WINDOW) for j in (0, WINDOW)]
    stacked = np.stack(cuts)
    return torch.from_numpy(stacked[:, :-1]), stacked[:, -1].astype("uint8")


def learning_rate(top: float, epoch: int, epochs: int, step: int, steps: int, warmup: int) -> float:
    """A cosine over the epochs, times a rise by step over the first `warmup` of them."""
    rate = top * (1 + math.cos(math.pi * epoch / epochs)) / 2
    return rate * (epoch * steps + step + 1) / (warmup * steps) if epoch < warmup else rate


def update(
    loss: torch.Tensor,
    model: torch.nn.Module,
    opt: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,  # pyright: ignore[reportPrivateImportUsage]
    clip: float,
) -> None:
    scaler.scale(loss).backward()
    if clip:
        scaler.unscale_(opt)  # first, or the limit would hold for the scaled gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
    scaler.step(opt)
    scaler.update()


@torch.no_grad()
def _predict(
    model: torch.nn.Module, x: torch.Tensor, device: torch.device, tta: bool = False
) -> np.ndarray:
    """Classes; with `tta` those of the mean softmax over four rotations."""
    x = x.to(device)
    with torch.autocast(device.type, enabled=device.type == "cuda"):
        if tta:
            turned = (model(torch.rot90(x, k, (2, 3))).float().softmax(1) for k in range(4))
            logits = torch.stack([torch.rot90(p, -k, (2, 3)) for k, p in enumerate(turned)]).mean(0)
        else:
            logits = model(x)
    return logits.argmax(1).cpu().numpy()  # raw: the live rule's threshold comes later


def validate(
    model: torch.nn.Module,
    tiles: dict[str, np.ndarray],
    device: torch.device,
    aux: dict[str, dict[str, np.ndarray]] | None = None,
    channels: list[dict] | tuple = (),
    tta: bool = False,
) -> dict[str, np.ndarray]:
    """{tile: 4x4 confusion matrix} over all four quarters of every tile."""
    model.eval()
    out = {}
    for name, tile in tiles.items():
        x, label = _quarters(tile, name, aux, channels)
        out[name] = confusion(_predict(model, x, device, tta), label)
    return out


def false_alarms(per_tile: dict[str, np.ndarray], names: list[str]) -> np.ndarray | None:
    """Each tile's share of the pixels called flood that are not; None without any."""
    count = np.array([per_tile[n][:2, 2].sum() for n in names], "float64")
    return count / count.sum() if count.any() else None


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
    left.set(xlabel="epoch", title="Training loss")
    # only the last epoch is scored: without a marker one point is invisible
    for key, label in (("val_macro", "mean over events (val_macro)"), ("val_flood_iou", "pooled")):
        right.plot(epochs, [h[key] for h in history], marker="o", label=label)
    right.set(xlabel="epoch", title="Flood IoU on val", ylim=(0, 1))
    right.legend()
    fig.savefig(work / "curves.png", dpi=120)
    plt.close(fig)


def _samples(
    work: Path,
    model: torch.nn.Module,
    tiles: dict,
    device: torch.device,
    aux: dict[str, dict[str, np.ndarray]] | None = None,
    channels: list[dict] | tuple = (),
) -> None:
    """First quarter-tiles of val that contain flood: images, label and prediction."""
    model.eval()
    flooded = [(n, t) for n, t in tiles.items() if (t[4] == 2).any()][:4]
    flooded = flooded or list(tiles.items())[:1]
    fig, axes = plt.subplots(
        len(flooded), 4, figsize=(12, 3 * len(flooded)), squeeze=False, layout="constrained"
    )
    colours = ListedColormap(["#e8e8e8", "#1f5fa8", "#d1495b", "#ffffff"])  # last: not labelled
    for row, (name, tile) in zip(axes, flooded, strict=True):
        x, label = _quarters(tile, name, aux, channels)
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


def run_config(run: str) -> dict:
    """The settings of one run: DEFAULTS, configs/train.toml, then the run's own table.

    A run with `aux` also holds its `channels`, resolved from configs/inputs.toml: stored with the
    run, so a later edit of that file cannot change it unnoticed.
    """
    config = tomllib.loads(CONFIG.read_text("utf-8"))
    own = (config.pop("runs") | tomllib.loads(SWEEP.read_text("utf-8"))["runs"])[run]
    if unknown := own.keys() - config.keys() - DEFAULTS.keys():
        raise ValueError(f"run {run}: unknown settings {sorted(unknown)}")  # else it trains M0
    config = DEFAULTS | config | own
    if config["arch"] not in models.ENCODERS:
        raise ValueError(f"run {run}: no arch {config['arch']} in kaggle/src/models.py")
    if config["mix_pre"] and "stats" not in config["aux"]:
        raise ValueError(f"run {run}: mix_pre needs stats, its passes were stored with them")
    if aux := config["aux"]:
        groups = tomllib.loads(INPUTS.read_text("utf-8"))
        if unknown := set(aux) - groups.keys():
            raise ValueError(f"run {run}: no inputs {sorted(unknown)} in {INPUTS}")
        config["channels"] = [c for g, cs in groups.items() if g in aux for c in cs]
    return config


def stored_config(run: str, work: Path) -> Path:
    """work/<run>/config.json, checked against run_config on the keys it has."""
    config, path = run_config(run), work / run / "config.json"
    if path.exists():
        # what a run older than these keys trained
        before = {k: DEFAULTS[k] for k in ("aux", "arch", "hard", "mix_pre", "dice")}
        before |= {k: DEFAULTS[k] for k in ("encoder_lr", "clip", "warmup")}
        old = before | json.loads(path.read_text("utf-8"))
        if changed := [k for k, v in old.items() if config.get(k) != v]:
            raise ValueError(f"run {run} started with other settings {changed}: add a new run id")
    return path


def limit(layer: str, split: str) -> float:
    return MAX_MISSING_OF.get((layer, split), MAX_MISSING[split])


def _stored(split: str, folder: Path, tiles: dict[str, Any]) -> dict[str, np.ndarray]:
    """What a layer's folder holds of a split, with train_extra if `tiles` has any of it."""
    parts, have = [split], {}
    if split == "train" and not tiles.keys() <= set(data.split_tiles("train")):
        parts.append("train_extra")
    for part in parts:
        with contextlib.suppress(FileNotFoundError):  # no part of this layer holds the split
            have |= data.load_split(part, folder)
    return have


def load_layers(
    channels: list[dict], splits: dict[str, dict], tiles_dir: Path
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, list[str]]]:
    """({layer: {tile: array}}, {split: tiles lacking a layer}) for what `channels` are made from.

    Raises when a layer misses more of a split than `limit`: also the guard against a run whose
    layers are not mounted.
    """
    aux: dict[str, dict[str, np.ndarray]] = {}
    lost: dict[str, set[str]] = {split: set() for split in splits}
    for layer in sorted({LAYER[c["name"]] for c in channels}):
        aux[layer] = {}
        for split, tiles in splits.items():
            have = _stored(split, tiles_dir / layer, tiles)
            gone = [n for n in tiles if n not in have]
            if len(gone) > limit(layer, split) * len(tiles):
                raise RuntimeError(
                    f"layer {layer} is missing for {len(gone) / len(tiles):.0%} of {split} "
                    f"({len(gone)} tiles), the limit is {limit(layer, split):.0%}"
                )
            aux[layer] |= {n: have[n] for n in tiles if n in have}
            lost[split] |= set(gone)
    return aux, {split: sorted(names) for split, names in lost.items()}


def ended(folder: Path) -> dict:
    """progress.json of a run's folder, {} before the run wrote one."""
    path = folder / "progress.json"
    return json.loads(path.read_text("utf-8")) if path.exists() else {}


def main(
    work: Path,
    tiles_dir: Path,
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
    """Train one run. With RANK and WORLD_SIZE set, as one of that many processes: `batch` is then
    the batch of all of them together, and only rank 0 writes to `work`.
    """
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))  # what "cuda" means from here
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    config = run_config(run)
    epochs = int(epochs or config["epochs"])
    per_tile, batch = int(per_tile or config["per_tile"]), int(batch or config["batch"])
    env = environment()
    print(json.dumps(env, indent=1))
    if rank:  # it does the same as rank 0, and nobody reads what it writes
        work = Path(tempfile.mkdtemp())
    work.mkdir(parents=True, exist_ok=True)
    number = 1
    if previous:
        number += json.loads((previous / "progress.json").read_text("utf-8"))["session"]
    # One clock, or a rank could stop while the others wait for it. Until the process group is
    # closed every rank must therefore call elapsed() and write() equally often.
    session = session_class(
        work,
        run,
        clock=lambda: _agreed(time.monotonic()),
        elapsed0=_agreed(session_age()),
        number=number,
    )
    opened = session.elapsed()

    train_tiles, val_tiles = (data.load_split(s, tiles_dir) for s in ("train", "val"))
    first_tiles = data.split_tiles("train", config["tiles"])  # the first by rank
    more = data.split_tiles("train_extra", config["tiles"] - len(first_tiles))
    if more:
        train_tiles |= data.load_split("train_extra", tiles_dir)
    names = {*first_tiles, *more}
    train_tiles = {n: t for n, t in train_tiles.items() if n in names}
    dry_tiles = data.load_split("dry_train", tiles_dir) if config["dry"] else {}
    channels, aux, missing = config.get("channels", []), {}, {}
    if channels:  # a tile without a layer is left out of this run
        splits = {"train": train_tiles, "dry_train": dry_tiles, "val": val_tiles}
        aux, missing = load_layers(channels, splits, tiles_dir)
        train_tiles, dry_tiles, val_tiles = (
            {n: t for n, t in tiles.items() if n not in missing[split]}
            for split, tiles in splits.items()
        )
        print("left out for a missing layer:", {s: len(m) for s, m in missing.items()})
    passes = None
    if config["mix_pre"]:
        have = _stored("train", tiles_dir / "passes", train_tiles)
        have |= _stored("dry_train", tiles_dir / "passes", dry_tiles)
        if gone := [n for n in (*train_tiles, *dry_tiles) if n not in have]:
            raise RuntimeError(f"no single passes of {len(gone)} tiles with statistics: {gone[:5]}")
        passes = {n: have[n] for n in (*train_tiles, *dry_tiles)}
    train_tiles |= dry_tiles  # ADR 0011: the same arrays, not a copy
    # val_macro is NaN or not by the labels alone: fail here, not after an epoch
    scores({n: confusion(t[4], t[4]) for n, t in val_tiles.items()})
    groups = [
        "dry" if n in dry_tiles else "flood" if (t[4] == 2).any() else "no_flood"
        for n, t in train_tiles.items()
    ]
    print(f"run {run}: train tiles {dict(Counter(groups))}, {len(val_tiles)} val tiles")
    weight = tile_weights(groups, config["shares"])
    crops = Crops(
        train_tiles,
        crop,
        per_tile,
        SEED,
        weight,
        aux=aux,
        channels=channels,
        hard=config["hard"],
        batch=batch,
        passes=passes,
    )
    criterion = loss_fn if config["dice"] else partial(loss_fn, dice=False)

    if max_hours is None:
        max_hours = MAX_GPU_HOURS if device.type == "cuda" else math.inf
    torch.manual_seed(SEED)
    checkpoint = next(previous.glob("checkpoint.pt"), None) if previous else None
    inputs = 4 + len(channels)
    weights_now = None if checkpoint else weights
    model = build_model(weights_now, config["pre"], inputs, config["arch"]).to(device)
    if world > 1 and device.type == "cuda":
        model = models.convert_sync_batchnorm(model)  # GPU only
    average = get_ema_multi_avg_fn(config["ema"])
    ema = AveragedModel(model, multi_avg_fn=average, use_buffers=True)
    params, ratios = [{"params": list(model.parameters())}], [1.0]
    if config["encoder_lr"] != 1:
        encoder = list(model.get_submodule("encoder").parameters())
        known = {id(p) for p in encoder}
        rest = [p for p in model.parameters() if id(p) not in known]
        params, ratios = [{"params": rest}, {"params": encoder}], [1.0, config["encoder_lr"]]
    opt = torch.optim.AdamW(params, config["lr"], weight_decay=1e-2)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")  # pyright: ignore
    history: list[dict] = []
    if checkpoint:
        saved = torch.load(checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(saved["model"])
        ema.load_state_dict(saved["ema"])
        opt.load_state_dict(saved["opt"])
        scaler.load_state_dict(saved["scaler"])
        history = saved["history"]
        if "chance" in saved:
            crops.chance = saved["chance"].cpu().numpy()
        # all of them: this session may train no epoch, and the next one resumes from here
        # the other two exist only once the last epoch has been scored
        for name in ("checkpoint.pt", "best.pt", "val_per_tile.json"):
            if (old := checkpoint.with_name(name)).exists():
                (work / name).write_bytes(old.read_bytes())
        _write_metrics(work, history)
        print(f"resuming after epoch {len(history)}")

    net = DistributedDataParallel(model) if world > 1 else model
    first = len(history)

    def step(epoch: int) -> None:
        began = session.elapsed()
        crops.epoch = epoch
        model.train()
        losses, waited = [], 0.0
        asked = time.monotonic()  # not session.elapsed(): the ranks must call that equally often
        loader, lr = batches(crops, batch, workers // world, rank, world), 0.0
        for i, (x, y) in enumerate(loader):
            waited += time.monotonic() - asked
            lr = learning_rate(config["lr"], epoch, epochs, i, len(loader), config["warmup"])
            for group, ratio in zip(opt.param_groups, ratios, strict=True):
                group["lr"] = lr * ratio
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                logits = net(x.to(device))
            loss = criterion(logits, y.to(device))
            update(loss, model, opt, scaler, config["clip"])
            ema.update_parameters(model)
            losses.append(loss.detach())
            asked = time.monotonic()
        print(f"loader wait {waited:.1f} s", flush=True)  # not in history: resumed runs keep theirs
        last = epoch + 1 == epochs  # only this one is scored: val picks no epoch
        mine = dict(list(val_tiles.items())[rank::world]) if last else {}
        loss = torch.stack(losses).mean().item()
        parts = _gathered((loss, validate(ema.module, mine, device, aux, channels)))
        loss = sum(loss for loss, _ in parts) / world
        if not math.isfinite(loss):  # before any save: the last good checkpoint stays
            raise Diverged(f"loss is {loss} in epoch {epoch + 1}")
        if config["hard"] and not last and (epoch + 1) % RESCORE == 0:
            # dry_train included, `val` never: these tiles are then drawn more often
            mine = dict(list(train_tiles.items())[rank::world])
            parts_hard = _gathered(validate(ema.module, mine, device, aux, channels))
            scored = {n: c for part in parts_hard for n, c in part.items()}
            crops.chance = false_alarms(scored, crops.names)
            count = 0 if crops.chance is None else np.count_nonzero(crops.chance)
            print(f"false alarms on {count} of {len(scored)} training tiles", flush=True)
        per_tile_val, macro, pooled = {}, None, None
        if last:
            scored = {n: c for _, part in parts for n, c in part.items()}
            per_tile_val = {n: scored[n] for n in val_tiles}
            macro, pooled = (round(v, 5) for v in scores(per_tile_val))
        history.append(
            {
                "epoch": epoch + 1,
                "loss": round(loss, 5),
                "val_macro": macro,
                "val_flood_iou": pooled,
                "lr": round(lr, 7),
                "seconds": round(session.elapsed() - began, 1),
            }
        )
        print(" | ".join(f"{k} {v}" for k, v in history[-1].items()), flush=True)
        # written before the checkpoint: after a crash in between, the epoch is repeated and
        # writes them again
        if last:
            _save(work / "best.pt", {"model": ema.module.state_dict(), "epoch": epoch + 1})
            counts = {n: c.tolist() for n, c in per_tile_val.items()}
            (work / "val_per_tile.json").write_text(json.dumps(counts), "utf-8")
        state = {"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict()}
        state |= {"scaler": scaler.state_dict(), "history": history}
        if crops.chance is not None:
            state["chance"] = torch.from_numpy(crops.chance)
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

    done, over = False, ""
    try:
        done = session.run_epochs(first, epochs, step)
    except (OverBudget, Diverged) as e:  # on every rank: they share the clock and the losses
        over = str(e)
    # finished only once the export is there: run_epochs has said True after the last epoch
    session.write(finished=False, epoch=len(history))
    if world > 1:  # not in a `finally`: after an error on one rank it would wait for the others
        dist.destroy_process_group()
    if rank:
        return {}
    if over:
        print(f"STOPPED: {over}", flush=True)
        session.write(finished=False, epoch=len(history), error=over)
    if over or not done:  # a half-trained run has no best.pt to export
        return json.loads((work / "progress.json").read_text("utf-8"))

    try:
        # without the training wrappers
        model = build_model(None, config["pre"], inputs, config["arch"]).to(device)
        model.load_state_dict(torch.load(work / "best.pt", weights_only=True)["model"])
        _curves(work, history)
        _samples(work, model, val_tiles, device, aux, channels)
        if config["arch"] == models.TEACHER:
            turned = validate(model, val_tiles, device, aux, channels, tta=True)
            counts = {n: c.tolist() for n, c in turned.items()}
            (work / "val_per_tile_tta.json").write_text(json.dumps(counts), "utf-8")
            env |= {"pretrained": models.TERRAMIND | {"sha256": models.TERRAMIND_SHA256}}
        else:
            fp32 = export(model, work / "model-fp32.onnx", inputs)  # moves the model to the CPU
            name, tile = next(iter(val_tiles.items()))
            x = _quarters(tile, name, aux, channels)[0][:1].numpy()
            env["onnx_vs_torch_max_logit_gap"] = check_gap(model, fp32, x)
        env |= {
            "run": run,
            "train_tiles": len(train_tiles),
            "dry_train_tiles": len(dry_tiles),
            "val_tiles": len(val_tiles),
            "splits_sha256": hashlib.sha256(data.SPLITS.read_bytes()).hexdigest(),
            "epochs": len(history),
            "processes": world,
            "gpu_hours_this_session": round((session.elapsed() - opened) / 3600, 3),
            "settings": config
            | {"epochs": epochs, "batch": batch, "per_tile": per_tile, "crop": crop},
            "seed": SEED,
            "weights": weights,
        }
        if channels:
            env["missing"] = missing
        (work / "env.json").write_text(json.dumps(env, indent=1), "utf-8")
    except Exception as e:  # returning keeps the output, so only this part is run again
        traceback.print_exc()
        session.write(finished=False, epoch=len(history), error=f"{type(e).__name__}: {e}")
    else:
        session.write(finished=done, epoch=len(history))
    return json.loads((work / "progress.json").read_text("utf-8"))


def follow(
    cmd: list[str], silence: float = SILENCE, env: dict[str, str] | None = None, tag: str = ""
) -> int:
    """Run cmd, print its output as it comes (the public log), return its exit code.

    Stops it after `silence` seconds without a line: a hang would eat the week's GPU quota.
    """
    path = {"PYTHONPATH": os.pathsep.join(sys.path), "PYTHONUNBUFFERED": "1"}
    env = os.environ | path | (env or {})
    pipe = subprocess.PIPE
    p = subprocess.Popen(
        cmd, stdout=pipe, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace", env=env
    )
    heard = time.monotonic()

    def watch() -> None:
        while p.poll() is None:
            if time.monotonic() - heard > silence:
                print(f"STOPPED: no output for {silence:.0f} s", flush=True)
                p.terminate()  # torch.distributed.run then stops its own children
                return
            time.sleep(min(silence, 5))

    threading.Thread(target=watch, daemon=True).start()
    assert p.stdout
    for line in p.stdout:
        heard = time.monotonic()
        print(tag + line, end="", flush=True)
    return p.wait()


def start(
    run: str, work: Path, unpacked: Path, previous: Path | None = None, gpu: int | None = None
) -> tuple[bool, str | None]:
    """Train one run in processes of its own, on one GPU or on all; (finished, error)."""
    if not run.isidentifier():  # scripts/kaggle_run.py downloads no other folder
        raise ValueError(f"run id {run}: letters, digits and _ only")
    config, folder = stored_config(run, work), work / run
    if not config.exists():
        folder.mkdir(parents=True, exist_ok=True)
        config.write_text(json.dumps(run_config(run), indent=1), "utf-8")
    if ended(folder).get("finished"):
        print(f"run {run}: finished in an earlier session", flush=True)
        return True, None
    args = [run, str(folder), str(unpacked)]
    if previous and (folder / "progress.json").exists():
        args.append(str(previous / run))
    if gpu is None:
        # with both of these it does not look up the host name, which can hang (--standalone does)
        here = ["--master-addr=127.0.0.1", "--master-port=29511"]
        ranks = f"--nproc-per-node={max(1, torch.cuda.device_count())}"
        cmd = [sys.executable, "-m", "torch.distributed.run", *here, ranks]
        code = follow([*cmd, "kaggle/src/train.py", *args])
    else:
        # one thread each, as torch.distributed.run sets: the runs side by side share the CPUs
        alone = {"RANK": "0", "WORLD_SIZE": "1", "LOCAL_RANK": "0", "OMP_NUM_THREADS": "1"}
        code = follow(
            [sys.executable, "kaggle/src/train.py", *args],
            env=alone | {"CUDA_VISIBLE_DEVICES": str(gpu)},
            tag=f"[{run}] ",
        )
    after = ended(folder)
    if after.get("finished"):  # the exit code alone does not undo a finished run
        return True, None
    return False, f"exit code {code}, see the log" if code else after.get("error")


def launch(
    work: Path | None = None, previous: Path | None = None, unpacked: Path = Path("/tmp/tiles")
) -> dict:
    """Train every run of configs/train.toml in work/<run>/, going on from an earlier session.

    Stops at the first run that does not finish and still ends normally, which keeps the output:
    the finished runs and the checkpoint. The next session goes on from there.
    """
    work = work or work_dir("train")
    previous = previous or find("train")
    runs = tomllib.loads(CONFIG.read_text("utf-8"))["runs"]
    number = 1
    if previous:
        number += json.loads((previous / "progress.json").read_text("utf-8"))["session"]
        # all of them first: the session after this one sees only this one's output
        for run in runs:
            if (previous / run).is_dir():
                shutil.copytree(previous / run, work / run, copy_function=shutil.copyfile)
    session = Session(work, "train", number=number)
    data.unpack(need("data"), unpacked)
    for run in runs:
        done, error = start(run, work, unpacked, previous)
        if not done:
            info = {"error": f"{run}: {error}"} if error else {}
            session.write(finished=False, run=run, **info)
            break
    else:
        session.write(finished=True)
    return json.loads((work / "progress.json").read_text("utf-8"))


if __name__ == "__main__":
    if "RANK" in os.environ:  # started by start()
        name, *folders = sys.argv[1:]
        workers = 2 * int(os.environ["WORLD_SIZE"])  # 2 per GPU, one GPU or all
        with open(os.devnull, "w") as nowhere:
            quiet = os.environ["RANK"] != "0"  # its errors still show
            with contextlib.redirect_stdout(nowhere) if quiet else contextlib.nullcontext():
                work, tiles_dir, *previous = map(Path, folders)
                main(work, tiles_dir, *previous, run=name, workers=workers)
    else:
        launch()
