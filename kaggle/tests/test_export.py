import copy

import export
import numpy as np
import onnxruntime as ort
import pytest
import torch
import train

from floodlens.infer import predict


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return train.build_model(None).eval()


def test_export_matches_torch_and_int8_runs(model, tmp_path):
    path = export.export(model, tmp_path / "fp32.onnx")
    s = ort.InferenceSession(path)
    assert [(i.name, i.shape, i.type) for i in s.get_inputs()] == [
        ("input", ["n", 4, 512, 512], "tensor(float)")
    ]
    assert [(o.name, o.shape) for o in s.get_outputs()] == [("logits", ["n", 3, 512, 512])]
    x = np.random.default_rng(0).normal(size=(2, 4, 512, 512)).astype("float32")
    assert export.check_gap(model, path, x) <= 1e-3

    other = copy.deepcopy(model)
    with torch.no_grad():
        next(other.segmentation_head.parameters()).add_(1)
    with pytest.raises(RuntimeError, match="differs from PyTorch"):
        export.check_gap(other, path, x)

    for name in ("per_channel", "head_fp32"):
        small = export.quantise(path, tmp_path / f"{name}.onnx", name, [x[:1]])
        assert small.stat().st_size < 25e6 < path.stat().st_size
        prob = predict(ort.InferenceSession(small), x[0])
        assert prob.shape == (3, 512, 512) and np.isfinite(prob).all()
