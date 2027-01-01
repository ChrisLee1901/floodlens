"""Run an exported model over any image size: overlapping 512 windows, blended edges."""

from typing import Any

import numpy as np

WINDOW, OVERLAP = 512, 64


def _starts(size: int, overlap: int) -> list[int]:
    return [*range(0, size - WINDOW, WINDOW - overlap), size - WINDOW]


def predict(session: Any, x: np.ndarray, overlap: int = OVERLAP, tta: bool = False) -> np.ndarray:
    """(C, H, W) input from `make_input` -> (3, H, W) class probabilities.

    `session` is an onnxruntime.InferenceSession, [N, C, 512, 512] -> [N, 3, 512, 512] logits.
    `tta` gives the mean over the image turned by 0, 90, 180 and 270 degrees.
    """
    if tta:
        mean = predict(session, x, overlap)
        for k in (1, 2, 3):
            turned = predict(session, np.rot90(x, k, (1, 2)), overlap)
            mean += np.rot90(turned, -k, (1, 2))
        return mean / 4
    height, width = x.shape[1:]
    # smaller than one window: pad with 0, which is what missing imagery looks like to the model
    x = np.pad(x, ((0, 0), (0, max(0, WINDOW - height)), (0, max(0, WINDOW - width))))
    # windows fade in over the overlap; at the image border the division below undoes it
    ramp = np.minimum(np.arange(WINDOW) + 0.5, overlap) / overlap
    ramp = np.minimum(ramp, ramp[::-1])
    weight = np.outer(ramp, ramp).astype("float32")

    name = session.get_inputs()[0].name
    out = np.zeros((3, *x.shape[1:]), dtype="float32")
    total = np.zeros(x.shape[1:], dtype="float32")
    for i in _starts(x.shape[1], overlap):
        for j in _starts(x.shape[2], overlap):
            at = (slice(None), slice(i, i + WINDOW), slice(j, j + WINDOW))
            logits = session.run(None, {name: x[at][None]})[0][0]
            e = np.exp(logits - logits.max(axis=0))
            out[at] += weight * (e / e.sum(axis=0))
            total[at[1:]] += weight
    return (out / total)[:, :height, :width]


def calibrate(prob: np.ndarray, temperature: float) -> np.ndarray:
    """p^(1/T) made to sum to 1 again; above 1 softens, 1 changes nothing."""
    prob = prob.astype("float32", copy=False)  # saved as float16, where small powers become 0
    if temperature == 1:
        return prob
    prob = prob ** (1 / temperature)
    return prob / prob.sum(axis=0)


def probabilities(session: Any, x: np.ndarray, cfg: dict) -> np.ndarray:
    """What `postprocess` decides on, made with the options of the model's own `cfg`."""
    prob = predict(session, x, cfg.get("overlap", OVERLAP), cfg.get("tta", False))
    return calibrate(prob, cfg.get("temperature", 1))


def is_flood(prob: Any, flood_threshold: float | None) -> Any:
    """Without a threshold: flood is the largest of the three classes (argmax)."""
    if flood_threshold is None:
        return (prob[2] > prob[0]) & (prob[2] > prob[1])
    return prob[2] >= flood_threshold


def classify(prob: Any, flood_threshold: float | None = None) -> Any:
    """(3, H, W) probabilities -> class map with the decision rule of `postprocess`, before its
    hysteresis, slope, size and season rules. Works on numpy arrays and torch tensors."""
    flood = is_flood(prob, flood_threshold)
    return flood * 2 + ~flood * (prob[1] > prob[0])
