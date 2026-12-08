"""One-off: build the committed test data and the drift reference from the Fashion-MNIST files of Lab 8.

    python scripts/prepare_data.py
Writes tests/data/regression_1000.npz (1000 fixed test images, seed 42) and reference/reference_features.npz
(per-image mean and std of 5000 training images, seed 42, normalised like in training).
"""
import gzip
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from service.preprocessing import image_features, normalize_uint8  # noqa: E402

RAW = ROOT.parent / "data" / "FashionMNIST" / "raw"


def idx(name, images):
    p = RAW / name
    data = p.read_bytes() if p.exists() else gzip.open(str(p) + ".gz").read()
    return np.frombuffer(data, np.uint8, offset=16).reshape(-1, 28, 28) if images else np.frombuffer(data, np.uint8, offset=8)


rng = np.random.default_rng(42)
Xte, yte = idx("t10k-images-idx3-ubyte", True), idx("t10k-labels-idx1-ubyte", False)
sel = np.sort(rng.choice(len(Xte), 1000, replace=False))
np.savez_compressed(ROOT / "tests/data/regression_1000.npz", images=Xte[sel], labels=yte[sel], indices=sel)

Xtr = idx("train-images-idx3-ubyte", True)
ref = np.sort(rng.choice(len(Xtr), 5000, replace=False))
feats = np.array([image_features(normalize_uint8(Xtr[i])) for i in ref])
np.savez_compressed(ROOT / "reference/reference_features.npz", mean=feats[:, 0], std=feats[:, 1], indices=ref)
print("regression images", sel.shape, "reference", feats.shape, "mean of means", feats[:, 0].mean().round(4))
