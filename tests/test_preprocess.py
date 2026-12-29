import numpy as np

from floodlens.preprocess import make_input, normalize, to_db


def test_to_db():
    out = to_db(np.array([1.0, 0.01, 0.0, -32768.0, np.nan], dtype="float32"))
    np.testing.assert_allclose(out[:2], [0, -20], atol=1e-5)
    assert np.isnan(out[2:]).all()


def test_normalize_clips_scales_per_band_and_zeroes_nan():
    db = np.array([[[-100.0, 40.0, -10.586, np.nan]], [[-35.0, 5.0, -17.680, np.nan]]])
    out = normalize(db)
    vv = [(-35 + 10.586) / 4.651, (5 + 10.586) / 4.651, 0, 0]
    vh = [(-35 + 17.680) / 5.936, (5 + 17.680) / 5.936, 0, 0]
    np.testing.assert_allclose(out, [[vv], [vh]], atol=1e-5)
    assert out.dtype == np.float32


def test_make_input_channel_order_is_pre_then_post():
    # four distinct values: swapping pre/post or vv/vh changes the result
    pre = np.array([0.1, 0.01]).reshape(2, 1, 1)
    post = np.array([1.0, 0.001]).reshape(2, 1, 1)
    expected = [
        (-10 + 10.586) / 4.651,
        (-20 + 17.680) / 5.936,
        (0 + 10.586) / 4.651,
        (-30 + 17.680) / 5.936,
    ]
    out = make_input(pre, post)
    assert out.shape == (4, 1, 1) and out.dtype == np.float32
    np.testing.assert_allclose(out[:, 0, 0], expected, atol=1e-5)


def test_make_input_appends_aux_channels():
    x = np.ones((2, 3, 3))
    out = make_input(x, x, aux=np.full((2, 3, 3), 0.5))
    assert out.shape == (6, 3, 3) and (out[4:] == 0.5).all()
