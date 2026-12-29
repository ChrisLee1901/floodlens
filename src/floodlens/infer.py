"""Run an exported model over any image size: 512 windows, 64 px overlap, blended edges."""

from typing import Any

import numpy as np

WINDOW, OVERLAP = 512, 64


def _starts(size: int) -> list[int]:
    return [*range(0, size - WINDOW, WINDOW - OVERLAP), size - WINDOW]


def predict(session: Any, x: np.ndarray) -> np.ndarray:
    """(C, H, W) input from `make_input` -> (3, H, W) class probabilities.

    `session` is an onnxruntime.InferenceSession, [N, C, 512, 512] -> [N, 3, 512, 512] logits.
    """
    height, width = x.shape[1:]
    # smaller than one window: pad with 0, which is what missing imagery looks like to the model
    x = np.pad(x, ((0, 0), (0, max(0, WINDOW - height)), (0, max(0, WINDOW - width))))
    # windows fade in over the overlap; at the image border the division below undoes it
    ramp = np.minimum(np.arange(WINDOW) + 0.5, OVERLAP) / OVERLAP
    ramp = np.minimum(ramp, ramp[::-1])
    weight = np.outer(ramp, ramp).astype("float32")

    name = session.get_inputs()[0].name
    out = np.zeros((3, *x.shape[1:]), dtype="float32")
    total = np.zeros(x.shape[1:], dtype="float32")
    for i in _starts(x.shape[1]):
        for j in _starts(x.shape[2]):
            at = (slice(None), slice(i, i + WINDOW), slice(j, j + WINDOW))
            logits = session.run(None, {name: x[at][None]})[0][0]
            e = np.exp(logits - logits.max(axis=0))
            out[at] += weight * (e / e.sum(axis=0))
            total[at[1:]] += weight
    return (out / total)[:, :height, :width]


def classify(prob: Any, flood_threshold: float) -> Any:
    """(3, H, W) probabilities -> class map with the decision rule of `postprocess`, before its
    slope, size and season rules. Works on numpy arrays and torch tensors."""
    flood = prob[2] >= flood_threshold
    return flood * 2 + ~flood * (prob[1] > prob[0])
