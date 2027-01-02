"""ONNX export, its check against PyTorch, and static INT8. Must not import train."""

from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

from floodlens.infer import WINDOW

MAX_GAP = 1e-3  # logits, ONNX FP32 against PyTorch


def export(model: torch.nn.Module, path: Path, channels: int = 4) -> Path:
    model = model.cpu().eval()
    torch.onnx.export(
        model,
        (torch.zeros(1, channels, WINDOW, WINDOW),),
        str(path),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "n"}, "logits": {0: "n"}},
        opset_version=17,
        dynamo=False,  # the new exporter only targets opset 18 and up
    )
    exported = onnx.load(path)  # it mislabels the output height and width
    for axis in (2, 3):
        exported.graph.output[0].type.tensor_type.shape.dim[axis].dim_value = WINDOW
    onnx.checker.check_model(exported)
    onnx.save(exported, path)
    return path


def check_gap(model: torch.nn.Module, path: Path, x: np.ndarray) -> float:
    """Largest logit difference between `model` and its export on `x`; raises above MAX_GAP."""
    with torch.no_grad():
        want = model.cpu().eval()(torch.from_numpy(x)).numpy()
    got = np.asarray(ort.InferenceSession(path).run(None, {"input": x})[0])
    gap = float(np.abs(got - want).max())
    if not gap <= MAX_GAP:  # NaN fails too
        raise RuntimeError(f"ONNX differs from PyTorch by {gap}")
    return gap


class _Reader(CalibrationDataReader):
    def __init__(self, batches: list[np.ndarray]):
        self.batches = iter(batches)

    def get_next(self) -> dict:
        x = next(self.batches, None)
        return {} if x is None else {"input": x}


def quantise(fp32: Path, path: Path, variant: str, batches: list[np.ndarray]) -> Path:
    """Static INT8 (QDQ), calibrated on `batches` of model input."""
    # folds the exporter's Identity nodes; without it the convolutions stay in float
    clean = path.with_suffix(".tmp")
    quant_pre_process(fp32, clean, skip_symbolic_shape=True)
    convs = [n.name for n in onnx.load(clean).graph.node if n.op_type == "Conv"]
    quantize_static(
        clean,
        path,
        _Reader(batches),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=variant != "per_tensor",
        # 7-bit weights: on CPUs without VNNI 8-bit ones overflow and change the result
        reduce_range=True,
        nodes_to_exclude=convs[-3:] if variant == "head_fp32" else [],
    )
    clean.unlink()
    return path
