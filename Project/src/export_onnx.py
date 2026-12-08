"""Export the trained baseline (models/baseline.pt) to ONNX for the service and check it against PyTorch.

    cd Project
    python src/export_onnx.py          # writes models/baseline.onnx
"""
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
N_IN = 107

model = nn.Sequential(nn.Linear(N_IN, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))
model.load_state_dict(torch.load(ROOT / "models" / "baseline.pt"))
model.eval()
out = ROOT / "models" / "baseline.onnx"
torch.onnx.export(model, torch.zeros(1, N_IN), str(out), input_names=["features"], output_names=["logit"],
                  dynamic_axes={"features": {0: "batch"}, "logit": {0: "batch"}}, opset_version=17)
x = torch.randn(64, N_IN)
ref = model(x).detach().numpy()
got = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"]).run(None, {"features": x.numpy()})[0]
diff = float(np.abs(ref - got).max())
assert diff < 1e-4, diff
print(f"{out} written, max |diff| vs PyTorch = {diff:.2e}")
