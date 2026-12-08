import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from service.app import app  # noqa: E402

EXAMPLE = json.loads((ROOT / "service" / "example_request.json").read_text())


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_predict(client):
    r = client.post("/predict", json=EXAMPLE)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["probability_over_50k"] <= 1 and body["prediction"] in ("<=50K", ">50K")


def test_high_income_profile_scores_higher_than_low(client):
    high = {**EXAMPLE["record"], "age": 45, "education": "Doctorate", "education-num": 16,
            "marital-status": "Married-civ-spouse", "occupation": "Exec-managerial", "relationship": "Husband",
            "capital-gain": 15000, "hours-per-week": 60}
    low = {**EXAMPLE["record"], "age": 20, "education": "11th", "education-num": 7, "occupation": "Other-service",
           "capital-gain": 0, "hours-per-week": 20}
    ph = client.post("/predict", json={"record": high}).json()["probability_over_50k"]
    pl = client.post("/predict", json={"record": low}).json()["probability_over_50k"]
    assert ph > pl


@pytest.mark.parametrize("change, text", [({"age": 5}, "age=5"), ({"sex": "robot"}, "sex"), ({"hours-per-week": "many"}, "number")])
def test_bad_values_give_400(client, change, text):
    r = client.post("/predict", json={"record": {**EXAMPLE["record"], **change}})
    assert r.status_code == 400 and text in r.json()["detail"]


def test_missing_field_gives_400(client):
    rec = dict(EXAMPLE["record"])
    del rec["age"]
    r = client.post("/predict", json={"record": rec})
    assert r.status_code == 400 and "missing" in r.json()["detail"]


def test_wrong_body_gives_400(client):
    assert client.post("/predict", json={"age": 3}).status_code == 400
