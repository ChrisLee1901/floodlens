"""The backbones of Task 2B.3, each under a U-Net decoder. `arch` of a run picks one.

timm and smp repeat the pretrained RGB weights of the first convolution over the input channels and
scale them by 3 / channels. A new model must have its weights' licence checked first (CLAUDE.md).
"""

import segmentation_models_pytorch as smp
import torch

# torch's own conversion drops the activation timm keeps inside its BatchNormAct2d (MobileNetV4)
from timm.layers.norm_act import convert_sync_batchnorm as convert_sync_batchnorm

ENCODERS = {  # weights: all Apache 2.0, checked 2027-01-01
    "resnet18": "resnet18",  # A0, the mark to beat
    "cpubone_b1": "tu-cpubone_b1_bfrobust",  # A1
    "mobilenetv4_m": "tu-mobilenetv4_conv_medium",  # A1b, only if A1 fails export or INT8
}


def build(
    arch: str,
    weights: str | None,
    channels: int = 4,
    unet: type[smp.Unet] = smp.Unet,
    **encoder,
) -> torch.nn.Module:
    # smp only asks a "tu-" encoder whether weights is None
    return unet(ENCODERS[arch], encoder_weights=weights, in_channels=channels, classes=3, **encoder)
