import pytest
import segmentation_models_pytorch as smp
import timm
import torch

import models

NEW = ["cpubone_b1", "mobilenetv4_m"]


@pytest.mark.parametrize("arch", models.ENCODERS)
def test_each_model_takes_4_plus_k_channels_and_gives_3_classes(arch):
    model = models.build(arch, None, channels=8)
    with torch.no_grad():
        assert model.eval()(torch.zeros(1, 8, 512, 512)).shape == (1, 3, 512, 512)
    # DistributedDataParallel stops on a parameter the loss does not reach
    model.train()(torch.randn(2, 8, 64, 64)).sum().backward()
    assert not [n for n, p in model.named_parameters() if p.grad is None]


def test_a0_is_the_model_of_the_runs_before_there_was_a_choice():
    torch.manual_seed(0)
    want = smp.Unet("resnet18", encoder_weights=None, in_channels=8, classes=3).state_dict()
    torch.manual_seed(0)
    got = models.build("resnet18", None, channels=8).state_dict()
    assert got.keys() == want.keys() and all(torch.equal(got[k], want[k]) for k in want)


def repeated(rgb: torch.Tensor) -> torch.Tensor:
    """RGB kernels repeated over 8 channels and divided by their number."""
    return rgb.repeat(1, 3, 1, 1)[:, :8] * (3 / 8)


@pytest.mark.parametrize("arch", NEW)
def test_the_pretrained_rgb_weights_are_repeated_over_the_channels(arch, tmp_path):
    torch.manual_seed(0)
    source = timm.create_model(models.ENCODERS[arch].removeprefix("tu-")).state_dict()
    torch.save(source, tmp_path / "rgb.pth")  # stands in for the download
    overlay = {"file": str(tmp_path / "rgb.pth")}
    model = models.build(arch, "imagenet", channels=8, pretrained_cfg_overlay=overlay)
    got = model.get_submodule("encoder.model").state_dict()
    first = {"cpubone_b1": ("stem_0.conv", "stem.0.conv"), "mobilenetv4_m": ("conv_stem",) * 2}
    here, there = (f"{n}.weight" for n in first[arch])
    torch.testing.assert_close(got[here], repeated(source[there]))
    last = [k for k in got if got[k].ndim == 4][-1]
    assert any(torch.equal(got[last], v) for v in source.values())  # the rest is loaded as it is


def test_the_pretrained_resnet18_weights_are_repeated_the_same_way(monkeypatch):
    source = smp.encoders.get_encoder("resnet18").state_dict()
    monkeypatch.setattr(smp.encoders, "hf_hub_download", lambda *a, **k: "unused")
    monkeypatch.setattr(smp.encoders, "load_file", lambda *a, **k: dict(source))
    got = models.build("resnet18", "imagenet", channels=8).get_submodule("encoder").state_dict()
    torch.testing.assert_close(got["conv1.weight"], repeated(source["conv1.weight"]))


def test_synchronised_batch_norm_keeps_the_activations_timm_puts_inside_it():
    torch.manual_seed(0)
    model = models.build("mobilenetv4_m", None, channels=8).eval()
    x = torch.randn(1, 8, 64, 64)
    with torch.no_grad():
        want = model(x)
        got = models.convert_sync_batchnorm(model).eval()(x)
    assert any(isinstance(m, torch.nn.SyncBatchNorm) for m in model.modules())
    torch.testing.assert_close(got, want)
