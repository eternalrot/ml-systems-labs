import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from service.app import ROOT, create_app
from service.preprocessing import normalize_uint8


@pytest.fixture(scope="session")
def data():
    d = np.load(ROOT / "tests/data/regression_1000.npz")
    return d["images"], d["labels"]


@pytest.fixture()
def log_path(tmp_path):
    return tmp_path / "requests.jsonl"


@pytest.fixture()
def client(log_path):
    # model path comes from LAB10_MODEL_PATH if set (CI uses this for the deliberately broken run)
    with TestClient(create_app(log_path=log_path)) as c:
        yield c


@pytest.fixture()
def good_image(data):
    return normalize_uint8(data[0][0]).tolist()


def read_log(path):
    return [json.loads(l) for l in path.read_text().splitlines()]
