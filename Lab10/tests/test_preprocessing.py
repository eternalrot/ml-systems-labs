import numpy as np
import pytest

from service.preprocessing import HIGH, LOW, InputError, image_features, normalize_uint8, softmax, validate_image


def test_normalize_uint8_matches_training_formula():
    img = np.array([[0, 255] * 14] * 28, dtype=np.uint8)
    out = normalize_uint8(img)
    assert out.dtype == np.float32 and out.shape == (28, 28)
    assert out[0, 0] == pytest.approx((0 - 0.2860) / 0.3530, abs=1e-6)
    assert out[0, 1] == pytest.approx((1 - 0.2860) / 0.3530, abs=1e-6)


def test_normalize_uint8_rejects_wrong_shape():
    with pytest.raises(InputError):
        normalize_uint8(np.zeros((27, 28), dtype=np.uint8))


def test_validate_image_returns_batch_of_one():
    arr = validate_image([[0.0] * 28 for _ in range(28)])
    assert arr.shape == (1, 1, 28, 28) and arr.dtype == np.float32


@pytest.mark.parametrize("bad, text", [
    ([[0.0] * 28 for _ in range(27)], "28 rows"),
    ([[0.0] * 27 for _ in range(28)], "row 0"),
    ("image", "list"),
    ([[0.0] * 27 + ["x"] for _ in range(28)], "only numbers"),
    ([[0.0] * 27 + [None] for _ in range(28)], "only numbers"),
    ([[0.0] * 27 + [float("nan")] for _ in range(28)], "NaN"),
    ([[0.0] * 27 + [LOW - 0.5] for _ in range(28)], "lie in"),
    ([[0.0] * 27 + [HIGH + 0.5] for _ in range(28)], "lie in"),
])
def test_validate_image_rejects_bad_input(bad, text):
    with pytest.raises(InputError, match=text):
        validate_image(bad)


def test_range_edges_are_accepted():
    validate_image([[LOW] * 28 for _ in range(28)])
    validate_image([[HIGH] * 28 for _ in range(28)])


def test_softmax_is_a_distribution():
    p = softmax(np.array([1.0, 2.0, 3.0, -1.0]))
    assert p.sum() == pytest.approx(1.0) and (p > 0).all() and p.argmax() == 2
    assert softmax(np.array([1000.0, 1001.0])).sum() == pytest.approx(1.0)      # no overflow


def test_image_features():
    mean, std = image_features(np.full((1, 1, 28, 28), 0.5, np.float32))
    assert mean == pytest.approx(0.5) and std == pytest.approx(0.0)
