import hashlib

import numpy as np
import pytest
import segmentation_models_pytorch as smp
import timm
import torch
from torch.nn import functional as F

import models
from floodlens.preprocess import normalize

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


# --- terramind_s, the teacher of Task 2B.5

S1RTC = "encoder_embeddings.untok_sen1rtc@224."


def ibm_state() -> dict[str, torch.Tensor]:
    """Random weights under the names and shapes of the published file, other inputs included."""
    vit = timm.create_model("vit_small_patch16_224", class_token=False, global_pool="")
    keys = vit.state_dict()
    state = {k.replace("blocks.", "encoder."): v for k, v in keys.items() if "blocks." in k}
    state |= {f"encoder_norm.{k}": torch.randn(384) for k in ("weight", "bias")}
    state |= {
        S1RTC + "pos_emb": torch.randn(1, 196, 384),
        S1RTC + "mod_emb": torch.randn(1, 1, 384),
    }
    state |= {S1RTC + "proj.weight": torch.randn(384, 512)}
    state["encoder_embeddings.untok_dem@224.proj.weight"] = torch.randn(384, 256)
    state["decoder.0.norm1.weight"] = torch.randn(384)
    return state


def publish(monkeypatch, path, state):
    """`state` in place of the published file; what was asked of Hugging Face is returned."""
    torch.save(state, path)
    asked = []
    monkeypatch.setattr(models, "hf_hub_download", lambda **k: asked.append(k) or str(path))
    monkeypatch.setattr(models, "TERRAMIND_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    return asked


def check_tokens(vit, state):
    """A pair of equal dates gives the tokens of the original two-channel embedding."""
    x = torch.randn(2, 2, 512, 512, dtype=torch.float64)
    # TerraTorch: "b d (nh ph) (nw pw) -> b (nh nw) (ph pw d)", then a linear layer without bias
    flat = x.unfold(2, 16, 16).unfold(3, 16, 16).permute(0, 2, 3, 4, 5, 1).reshape(2, 1024, 512)
    grid = state[S1RTC + "pos_emb"].double().reshape(1, 14, 14, 384).permute(0, 3, 1, 2)
    grid = F.interpolate(grid, size=(32, 32), mode="bicubic", align_corners=False)
    want = F.linear(flat, state[S1RTC + "proj.weight"].double())
    want = want + grid.flatten(2).transpose(1, 2) + state[S1RTC + "mod_emb"].double()
    vit = vit.double()
    got = vit._pos_embed(vit.patch_embed(torch.cat([x, x], 1)))
    assert (got - want).abs().max() <= 1e-5


def test_the_teacher_takes_over_the_published_weights(monkeypatch, tmp_path):
    state = ibm_state()
    asked = publish(monkeypatch, tmp_path / "w.pt", state)
    vit = models.build("terramind_s", "imagenet", channels=8).get_submodule("encoder")
    assert asked == [models.TERRAMIND]
    got = vit.state_dict()
    for k, v in state.items():
        if k.startswith("encoder."):
            assert torch.equal(got[k.replace("encoder.", "blocks.", 1)], v)
    assert torch.equal(got["norm.weight"], state["encoder_norm.weight"])
    check_tokens(vit, state)


def test_wrong_weights_of_the_teacher_are_an_error_not_a_random_start(monkeypatch, tmp_path):
    state = ibm_state()
    publish(monkeypatch, tmp_path / "w.pt", state | {"encoder.12.norm1.weight": torch.ones(384)})
    with pytest.raises(RuntimeError, match="blocks.12"):
        models.build("terramind_s", "imagenet", channels=8)
    del state["encoder.3.attn.qkv.bias"]
    publish(monkeypatch, tmp_path / "w.pt", state)
    with pytest.raises(RuntimeError, match="blocks.3.attn.qkv.bias"):
        models.build("terramind_s", "imagenet", channels=8)
    monkeypatch.setattr(models, "TERRAMIND_SHA256", "0" * 64)
    with pytest.raises(RuntimeError, match="sha256"):
        models.build("terramind_s", "imagenet", channels=8)


def test_the_teacher_reads_the_radar_in_its_own_normalisation():
    db = np.random.default_rng(0).uniform(-30, 0, (2, 8, 8)).astype("float32")
    db[:, 0, 0] = np.nan
    want = (db - np.reshape([-10.93, -17.329], (2, 1, 1))) / np.reshape([4.391, 4.459], (2, 1, 1))
    want[:, 0, 0] = 0
    got = models.to_s1rtc(torch.from_numpy(np.concatenate([normalize(db)] * 2))[None])[0].numpy()
    np.testing.assert_allclose(got, np.concatenate([want, want]), atol=1e-5)
    assert (got[:, 0, 0] == 0).all()


def test_the_teacher_tells_before_from_after(monkeypatch, tmp_path):
    publish(monkeypatch, tmp_path / "w.pt", ibm_state())
    model = models.build("terramind_s", "imagenet", channels=8).eval()
    x = torch.randn(1, 8, 64, 64)
    swapped = x[:, [2, 3, 0, 1, 4, 5, 6, 7]]
    vit = model.get_submodule("encoder")
    with torch.no_grad():
        # the patch weights of the two dates are equal, so only the stem can tell
        torch.testing.assert_close(
            vit(models.to_s1rtc(x[:, :4])), vit(models.to_s1rtc(swapped[:, :4]))
        )
        assert (model(x) - model(swapped)).abs().max() > 1e-2


@pytest.mark.network
def test_the_published_weights_are_the_pinned_ones():
    vit = models.build("terramind_s", "imagenet", channels=8).get_submodule("encoder")
    path = models.hf_hub_download(**models.TERRAMIND)
    state = torch.load(path, map_location="cpu", weights_only=True)
    assert torch.equal(
        vit.state_dict()["blocks.11.mlp.fc2.weight"], state["encoder.11.mlp.fc2.weight"]
    )
    check_tokens(vit, state)
