import numpy as np
import pytest

from floodlens.infer import classify, predict


class FakeSession:
    """Stands in for onnxruntime.InferenceSession; `logits(x)` maps (1, C, 512, 512) to (3, ...)."""

    def __init__(self, logits):
        self.logits, self.shapes = logits, []

    def get_inputs(self):
        return [type("I", (), {"name": "input"})]

    def run(self, _, feeds):
        x = feeds["input"]
        self.shapes.append((x.shape, x.dtype))
        return [np.stack(self.logits(x), axis=1).astype("float32")]


def pixelwise(x):
    return [x[:, 0], x[:, 1], x[:, 2]]


@pytest.mark.parametrize("shape", [(512, 512), (1024, 1024), (700, 1300), (300, 520)])
def test_predict_covers_any_size_and_agrees_with_a_pixelwise_model(shape):
    x = np.random.default_rng(0).normal(size=(4, *shape)).astype("float32")
    session = FakeSession(pixelwise)
    prob = predict(session, x)
    e = np.exp(x[:3])
    assert prob.shape == (3, *shape) and prob.dtype == np.float32
    np.testing.assert_allclose(prob, e / e.sum(axis=0), atol=1e-5)
    assert set(session.shapes) == {((1, 4, 512, 512), np.dtype("float32"))}


def test_predict_blends_window_edges():
    calls = iter(range(100))

    def one_class_per_window(x):
        on = next(calls) % 2 == 0
        level = np.full(x[:, 0].shape, 20.0 if on else -20.0)
        return [level, -level, -level]

    prob = predict(FakeSession(one_class_per_window), np.zeros((4, 512, 960), "float32"))
    row = prob[0, 256]
    assert row[:448] == pytest.approx(1) and row[512:] == pytest.approx(0, abs=1e-6)
    ramp = row[448:512]
    assert (np.diff(ramp) < 0).all() and abs(np.diff(row)).max() < 0.03  # no seam
    np.testing.assert_allclose(prob.sum(axis=0), 1, atol=1e-5)


def test_classify_matches_the_production_threshold_rule():
    prob = np.array([[0.4, 0.2, 0.3], [0.1, 0.5, 0.25], [0.5, 0.3, 0.45]]).reshape(3, 1, 3)
    # last pixel: flood is the largest class but under the threshold
    assert classify(prob, 0.5).tolist() == [[2, 1, 0]]
