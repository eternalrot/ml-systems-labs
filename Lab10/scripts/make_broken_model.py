"""One-off: an UNTRAINED student CNN exported to ONNX. It is used only to show a failing CI run
(workflow_dispatch with broken_model=true): the API still works, but the regression test fails.
Needs torch (not part of the CI requirements)."""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT.parent / "Lab8" / "src"))
from models import student  # noqa: E402

torch.manual_seed(0)
m = student().eval()
torch.onnx.export(m, torch.randn(1, 1, 28, 28), str(ROOT / "tests/data/broken_model.onnx"), input_names=["image"],
                  output_names=["logits"], dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17)
print("written")
