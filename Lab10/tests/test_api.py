import pytest

from tests.conftest import read_log


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model_loads"] == 1 and len(body["model_sha256"]) == 16


def test_predict_returns_ten_probabilities(client, good_image):
    r = client.post("/predict", json={"image": good_image})
    assert r.status_code == 200
    body = r.json()
    assert len(body["probabilities"]) == 10
    assert sum(body["probabilities"]) == pytest.approx(1.0, abs=1e-6)
    assert 0 <= body["prediction"] <= 9 and body["confidence"] == pytest.approx(max(body["probabilities"]))


def test_model_is_loaded_only_once(client, good_image):
    for _ in range(5):
        client.post("/predict", json={"image": good_image})
    assert client.get("/health").json()["model_loads"] == 1
    assert client.get("/health").json()["requests_served"] == 5


@pytest.mark.parametrize("payload, text", [
    ({"image": [[0.0] * 28 for _ in range(27)]}, "28 rows"),
    ({"image": [[0.0] * 28 for _ in range(28)][:1]}, "28 rows"),
    ({"image": [[5.0] * 28 for _ in range(28)]}, "lie in"),
    ({"image": [["a"] * 28 for _ in range(28)]}, "only numbers"),
    ({"image": "not an image"}, "request body"),
    ({"pixels": []}, "request body"),
])
def test_bad_input_gives_clear_400(client, payload, text):
    r = client.post("/predict", json=payload)
    assert r.status_code == 400
    assert r.json()["error"] == "invalid_input" and text in r.json()["detail"]


def test_malformed_json_gives_400(client):
    r = client.post("/predict", content=b"{not json", headers={"content-type": "application/json"})
    assert r.status_code == 400


def test_requests_are_logged(client, good_image, log_path):
    client.post("/predict", json={"image": good_image})
    client.post("/predict", json={"image": [[9.0] * 28 for _ in range(28)]})
    recs = read_log(log_path)
    assert [r["status"] for r in recs] == [200, 400]
    ok = recs[0]
    for key in ["ts", "input_hash", "prediction", "confidence", "latency_ms", "mean", "std"]:
        assert key in ok
    assert len(ok["input_hash"]) == 16 and 0 <= ok["confidence"] <= 1 and ok["latency_ms"] > 0
    assert recs[1]["prediction"] is None and "error" in recs[1]


def test_same_input_same_hash(client, good_image, log_path):
    for _ in range(2):
        client.post("/predict", json={"image": good_image})
    a, b = read_log(log_path)
    assert a["input_hash"] == b["input_hash"] and a["prediction"] == b["prediction"]
