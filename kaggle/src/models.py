"""The backbones of Tasks 2B.3 and 2B.5, each under a U-Net decoder. `arch` of a run picks one.

timm and smp repeat the pretrained RGB weights of the first convolution over the input channels and
scale them by 3 / channels. A new model must have its weights' licence checked first (CLAUDE.md).
"""

import hashlib
from typing import Any

import segmentation_models_pytorch as smp
import timm
import torch
from huggingface_hub import hf_hub_download
from segmentation_models_pytorch.base.heads import SegmentationHead
from segmentation_models_pytorch.base.initialization import initialize_decoder, initialize_head
from segmentation_models_pytorch.base.modules import Conv2dReLU
from segmentation_models_pytorch.decoders.unet.decoder import UnetDecoder

# torch's own conversion drops the activation timm keeps inside its BatchNormAct2d (MobileNetV4)
from timm.layers.norm_act import convert_sync_batchnorm as convert_sync_batchnorm
from torch.nn import functional as F

from floodlens.infer import WINDOW
from floodlens.preprocess import MEAN, STD

TEACHER = "terramind_s"  # Task 2B.5: never exported, it only teaches
# Weights: Apache 2.0 by their model cards (checked 2027-01-01), except ResNet18, whose licence is
# stated differently by source (ADR 0017): `other` on smp-hub (the file is torchvision's),
# BSD-3-Clause for timm's copy, and torchvision says weights may carry conditions of the dataset
# they were trained on (ImageNet: non-commercial use).
ENCODERS = {
    "resnet18": "resnet18",  # A0, the mark to beat
    "cpubone_b1": "tu-cpubone_b1_bfrobust",  # A1
    "mobilenetv4_m": "tu-mobilenetv4_conv_medium",  # A1b, only if A1 fails export or INT8
    TEACHER: "vit_small_patch16_224",  # with the weights of TERRAMIND
}
TERRAMIND: dict[str, Any] = {
    "repo_id": "ibm-esa-geospatial/TerraMind-1.0-small",
    "filename": "TerraMind_v1_small.pt",
    "revision": "960f7549bfe9d7a08946860042f83badd604c779",
}
TERRAMIND_SHA256 = "755e9cce9483fd61334ef66c79f805406db5151a8b44a685c8fbbe023c684701"
# dB, (VV, VH): untok_sen1rtc@224 of v1_pretraining_mean and _std in TerraTorch
S1RTC_MEAN, S1RTC_STD = (-10.93, -17.329), (4.391, 4.459)


def to_s1rtc(x: torch.Tensor) -> torch.Tensor:
    """Our four radar channels in TerraMind's normalisation; missing pixels (0) stay 0."""
    mean, std, ours_mean, ours_std = (
        x.new_tensor(v).view(1, 2, 1, 1).repeat(1, 2, 1, 1)
        for v in (S1RTC_MEAN, S1RTC_STD, MEAN.ravel(), STD.ravel())
    )
    return torch.where(x == 0, 0, (x * ours_std + ours_mean - mean) / std)


def terramind_weights() -> dict[str, torch.Tensor]:
    """The pinned S1RTC encoder under timm's names, for a before|after pair of WINDOW pixels."""
    path = hf_hub_download(**TERRAMIND)
    with open(path, "rb") as f:
        if (got := hashlib.file_digest(f, "sha256").hexdigest()) != TERRAMIND_SHA256:
            raise RuntimeError(f"{path}: sha256 {got}, not that of the pinned TerraMind weights")
    state = torch.load(path, map_location="cpu", weights_only=True)
    embedding = "encoder_embeddings.untok_sen1rtc@224."
    out = {
        k.replace("encoder.", "blocks.", 1): v for k, v in state.items() if k.startswith("encoder.")
    }
    out |= {f"norm.{k}": state[f"encoder_norm.{k}"] for k in ("weight", "bias")}
    # a linear layer over (row, column, channel): joined by channel, never as flat matrices
    patch = state[embedding + "proj.weight"].reshape(384, 16, 16, 2)
    out["patch_embed.proj.weight"] = torch.cat([patch, patch], -1).permute(0, 3, 1, 2) / 2
    out["patch_embed.proj.bias"] = torch.zeros(384)  # TerraMind has none there
    grid = state[embedding + "pos_emb"].reshape(1, 14, 14, 384).permute(0, 3, 1, 2)
    grid = F.interpolate(grid, size=(WINDOW // 16,) * 2, mode="bicubic", align_corners=False)
    out["pos_embed"] = grid.flatten(2).transpose(1, 2) + state[embedding + "mod_emb"]
    return out


class TerraMind(torch.nn.Module):
    """TerraMind-1.0-small on the radar pair, a pyramid of its blocks 3, 6, 9 and 12, smp's U-Net
    decoder. All channels also reach the decoder through a small stem, at half size: the patch
    weights of the two dates start equal, so the encoder alone cannot tell before from after."""

    def __init__(self, weights: str | None, channels: int):
        super().__init__()
        # `encoder` holds the pretrained part only: what `encoder_lr` of a run slows down
        self.encoder = timm.create_model(
            ENCODERS[TEACHER],
            img_size=WINDOW,
            in_chans=4,
            class_token=False,
            global_pool="",
            num_classes=0,
            dynamic_img_size=True,  # tests use smaller crops
        )
        if weights:
            self.encoder.load_state_dict(terramind_weights())
        self.stem = torch.nn.Sequential(
            Conv2dReLU(channels, 32, 3, padding=1, stride=2),
            Conv2dReLU(32, 64, 3, padding=1),
        )

        def up(into: int, out: int) -> list[torch.nn.Module]:
            conv = torch.nn.ConvTranspose2d(into, out, 2, stride=2)
            return [conv, torch.nn.BatchNorm2d(out), torch.nn.ReLU()]

        self.pyramid = torch.nn.ModuleList(  # strides 4, 8, 16 and 32
            [
                torch.nn.Sequential(*up(384, 192), *up(192, 96)),
                torch.nn.Sequential(*up(384, 192)),
                torch.nn.BatchNorm2d(384),
                torch.nn.MaxPool2d(2),
            ]
        )
        self.decoder = UnetDecoder((channels, 64, 96, 192, 384, 384), (256, 128, 64, 32, 16))
        self.head = SegmentationHead(16, 3)
        initialize_decoder(self.decoder)
        initialize_head(self.head)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        last, blocks = self.encoder.forward_intermediates(  # pyright: ignore[reportCallIssue]
            to_s1rtc(x[:, :4]), indices=[2, 5, 8], output_fmt="NCHW"
        )
        blocks.append(last.transpose(1, 2).reshape(blocks[0].shape))  # after the final norm
        levels = [level(b) for level, b in zip(self.pyramid, blocks, strict=True)]
        return self.head(self.decoder([x, self.stem(x), *levels]))


def build(
    arch: str,
    weights: str | None,
    channels: int = 4,
    unet: type[smp.Unet] = smp.Unet,
    **encoder,
) -> torch.nn.Module:
    if arch == TEACHER:
        if unet is not smp.Unet:  # PostOnly would be ignored without a word
            raise ValueError(f"{TEACHER} has its own decoder, not {unet.__name__}")
        return TerraMind(weights, channels)
    # smp only asks a "tu-" encoder whether weights is None
    return unet(ENCODERS[arch], encoder_weights=weights, in_channels=channels, classes=3, **encoder)
