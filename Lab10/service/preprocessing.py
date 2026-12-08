"""Input schema and preprocessing. Input: 28x28 grayscale float32, normalised with (x/255 - mean) / std."""
import numpy as np

MEAN, STD = 0.2860, 0.3530
SHAPE = (28, 28)
LOW, HIGH = (0.0 - MEAN) / STD, (1.0 - MEAN) / STD      # range of a normalised image: [-0.8102, 2.0227]
TOL = 1e-3


class InputError(ValueError):
    """The request body does not match the input schema; the API turns it into a 400 response."""


def normalize_uint8(img):
    """uint8 image (0-255), shape 28x28 -> float32 normalised, same as training."""
    img = np.asarray(img)
    if img.shape != SHAPE:
        raise InputError(f"expected shape {SHAPE}, got {img.shape}")
    return ((img.astype(np.float32) / 255.0 - MEAN) / STD).astype(np.float32)


def validate_image(obj):
    """Check a parsed JSON value and return a float32 array of shape (1, 1, 28, 28)."""
    if not isinstance(obj, list) or len(obj) != SHAPE[0]:
        got = len(obj) if isinstance(obj, list) else type(obj).__name__
        raise InputError(f"image must be a list of {SHAPE[0]} rows, got {got}")
    for i, row in enumerate(obj):
        if not isinstance(row, list) or len(row) != SHAPE[1]:
            got = len(row) if isinstance(row, list) else type(row).__name__
            raise InputError(f"row {i} must be a list of {SHAPE[1]} numbers, got {got}")
        for v in row:
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise InputError(f"image must contain only numbers, found {v!r} in row {i}")
    arr = np.asarray(obj, dtype=np.float32)
    if not np.isfinite(arr).all():
        raise InputError("image contains NaN or infinite values")
    lo, hi = float(arr.min()), float(arr.max())
    if lo < LOW - TOL or hi > HIGH + TOL:
        raise InputError(f"values must be normalised and lie in [{LOW:.4f}, {HIGH:.4f}], found min {lo:.4f} max {hi:.4f}")
    return arr.reshape(1, 1, *SHAPE)


def softmax(logits):
    z = np.asarray(logits, dtype=np.float64)
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def image_features(arr):
    """Two scalar features per image used for drift monitoring."""
    return float(np.mean(arr)), float(np.std(arr))
