"""Fashion-MNIST in [0,1] pixel space. The model takes [0,1] images, so FGSM and clipping work in pixel space."""
import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
CFG = yaml.safe_load(open(ROOT / "config.yaml"))


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def epochs():
    return int(os.environ.get("LAB11_EPOCHS", CFG["train"]["epochs"]))      # short runs for testing


def _idx(path, images):
    b = Path(path).read_bytes()
    return np.frombuffer(b, np.uint8, offset=16).reshape(-1, 1, 28, 28) if images else np.frombuffer(b, np.uint8, offset=8)


def load_fmnist():
    raw = (ROOT / CFG["data"]["fmnist_raw"]).resolve()
    X = torch.tensor(_idx(raw / "train-images-idx3-ubyte", True).copy()).float() / 255
    y = torch.tensor(_idx(raw / "train-labels-idx1-ubyte", False).astype(np.int64))
    Xte = torch.tensor(_idx(raw / "t10k-images-idx3-ubyte", True).copy()).float() / 255
    yte = torch.tensor(_idx(raw / "t10k-labels-idx1-ubyte", False).astype(np.int64))
    g = torch.Generator().manual_seed(CFG["seed"])                          # same split as Lab 8
    perm = torch.randperm(len(X), generator=g)
    v = CFG["data"]["val_size"]
    return (X[perm[v:]], y[perm[v:]]), (X[perm[:v]], y[perm[:v]]), (Xte, yte)


class Normalized(nn.Module):
    """Takes images in [0,1], applies the training normalisation, then the CNN."""

    def __init__(self, net):
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.tensor(CFG["data"]["normalize_mean"]))
        self.register_buffer("std", torch.tensor(CFG["data"]["normalize_std"]))

    def forward(self, x):
        return self.net((x - self.mean) / self.std)


@torch.no_grad()
def accuracy(model, X, y, bs=1000):
    model.eval()
    return sum((model(X[i:i + bs]).argmax(1) == y[i:i + bs]).sum().item() for i in range(0, len(X), bs)) / len(X)
