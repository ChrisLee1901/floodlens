import numpy as np
import pytest

from floodlens.infer import calibrate, classify, predict, probabilities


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


@pytest.mark.parametrize("overlap", [64, 128, 256])
def test_every_overlap_covers_the_image_without_a_seam(overlap):
    calls = iter(range(100))

    def one_class_per_window(x):
        level = np.full(x[:, 0].shape, 20.0 if next(calls) % 2 == 0 else -20.0)
        return [level, -level, -level]

    session = FakeSession(one_class_per_window)
    prob = predict(session, np.zeros((4, 512, 1024 - overlap), "float32"), overlap)
    assert len(session.shapes) == 2
    row = prob[0, 256]
    assert row[0] == pytest.approx(1) and row[-1] == pytest.approx(0, abs=1e-6)
    assert abs(np.diff(row)).max() < 2 / overlap
    np.testing.assert_allclose(prob.sum(axis=0), 1, atol=1e-5)


def test_tta_is_the_mean_softmax_of_four_rotations_turned_back():
    x = np.random.default_rng(1).normal(size=(4, 300, 700)).astype("float32")
    session = FakeSession(pixelwise)
    np.testing.assert_allclose(predict(session, x, tta=True), predict(session, x), atol=1e-5)

    def top_half(x):  # not rotation invariant: flood in the upper half of every window
        level = np.where(np.arange(512)[None, :, None] < 256, 20.0, -20.0)
        level = np.broadcast_to(level, x[:, 0].shape)
        return [-level, -level * 0 - 20, level]

    prob = predict(FakeSession(top_half), np.zeros((4, 512, 512), "float32"), tta=True)
    corners = prob[2][[10, 10, 500, 500], [10, 500, 10, 500]]
    np.testing.assert_allclose(corners, 0.5, atol=1e-5)  # each corner is on top in two of four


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


def test_no_threshold_is_the_argmax_of_the_three_classes():
    prob = np.random.default_rng(0).dirichlet([1, 1, 1], size=(20, 30)).transpose(2, 0, 1)
    assert (classify(prob) == prob.argmax(axis=0)).all()
    assert classify(np.array([0.34, 0.2, 0.46]).reshape(3, 1, 1)).item() == 2  # under 0.5
    assert classify(np.array([0.0, 0.48, 0.52]).reshape(3, 1, 1), 0.55).item() == 1


def test_temperature():
    prob = np.array([0.1, 0.2, 0.7], "float32").reshape(3, 1, 1)
    assert calibrate(prob, 1.0) is prob
    for t in (0.5, 2.0):
        want = prob ** (1 / t) / (prob ** (1 / t)).sum()
        got = calibrate(prob, t)
        assert got.dtype == np.float32
        np.testing.assert_allclose(got, want, rtol=1e-5)
    assert calibrate(prob, 2.0)[2] < prob[2] < calibrate(prob, 0.5)[2]


def test_saved_float16_probabilities_are_calibrated_as_live_ones():
    live = np.array([1e-4, 2e-4, 0.9997], "float32").reshape(3, 1, 1)
    saved = live.astype("float16")
    got = calibrate(saved, 0.5)  # 1e-8 is 0 in float16
    assert got.dtype == np.float32 and (got > 0).all()
    np.testing.assert_allclose(got, calibrate(live, 0.5), rtol=0.01)
    assert calibrate(saved, 1).dtype == np.float32


def test_probabilities_follow_the_options_of_the_model():
    x = np.random.default_rng(0).normal(size=(4, 512, 960)).astype("float32")
    session = FakeSession(pixelwise)
    np.testing.assert_array_equal(probabilities(session, x, {}), predict(session, x))
    session.shapes.clear()
    got = probabilities(session, x, {"overlap": 256, "tta": True, "temperature": 2.0})
    assert len(session.shapes) == 4 * 3
    np.testing.assert_allclose(got, calibrate(predict(session, x), 2.0), atol=1e-5)
