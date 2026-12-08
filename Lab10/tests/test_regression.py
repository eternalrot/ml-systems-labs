"""Accuracy of the deployed artifact (through the API) on 1000 fixed test images must stay above
the Lab 8 accuracy minus 0.02."""
import yaml

from service.app import ROOT
from service.preprocessing import normalize_uint8

CFG = yaml.safe_load(open(ROOT / "config.yaml"))
THRESHOLD = CFG["lab8"]["test_accuracy"] - CFG["lab8"]["regression_margin"]      # 0.9043 - 0.02 = 0.8843


def test_accuracy_on_1000_fixed_images(client, data):
    images, labels = data
    assert len(images) == 1000
    correct = 0
    for img, y in zip(images, labels):
        r = client.post("/predict", json={"image": normalize_uint8(img).tolist()})
        assert r.status_code == 200
        correct += int(r.json()["prediction"] == int(y))
    acc = correct / len(images)
    print(f"accuracy on 1000 fixed images: {acc:.4f} (threshold {THRESHOLD:.4f})")
    assert acc >= THRESHOLD, f"accuracy {acc:.4f} is below the threshold {THRESHOLD:.4f}"
