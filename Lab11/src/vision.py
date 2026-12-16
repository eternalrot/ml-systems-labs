"""Lab 11, tasks 1, 2 and the bit-flip stretch: corruptions, FGSM, adversarial training on the Fashion-MNIST CNN.

    cd Lab11
    python src/vision.py              # train the adversarially trained model (about 10 min), all evaluations
    LAB11_EPOCHS=1 python src/vision.py   # quick test
"""
import math
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torchvision.transforms.functional import gaussian_blur

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CFG, ROOT, Normalized, accuracy, epochs, load_fmnist, seed_all  # noqa: E402
from models import baseline  # noqa: E402

RES, CK = ROOT / "results", ROOT / "checkpoints"
RES.mkdir(exist_ok=True)
CK.mkdir(exist_ok=True)


# ------------------------------------------------------------------ corruptions and FGSM (pixel space, [0,1])
def gaussian_noise(x, sigma, seed=42):
    g = torch.Generator().manual_seed(seed)
    return (x + sigma * torch.randn(x.shape, generator=g)).clamp(0, 1)


def blur(x, radius):
    if radius == 0:
        return x
    k = 2 * math.ceil(3 * radius) + 1
    return gaussian_blur(x, [k, k], [float(radius), float(radius)])


def brightness(x, factor):
    return (x * factor).clamp(0, 1)


def fgsm(model, x, y, eps):
    """x_adv = clip(x + eps * sign(d loss / d x), 0, 1)."""
    if eps == 0:
        return x
    model.eval()
    x = x.clone().requires_grad_(True)
    loss = F.cross_entropy(model(x), y)
    grad, = torch.autograd.grad(loss, x)
    return (x + eps * grad.sign()).clamp(0, 1).detach()


def acc_under(model, X, y, fn, bs=1000):
    model.eval()
    ok = 0
    for i in range(0, len(X), bs):
        xb = fn(X[i:i + bs], y[i:i + bs])
        with torch.no_grad():
            ok += (model(xb).argmax(1) == y[i:i + bs]).sum().item()
    return ok / len(X)


def acc_fgsm(model, X, y, eps, bs=1000):
    ok = 0
    for i in range(0, len(X), bs):
        xb = fgsm(model, X[i:i + bs], y[i:i + bs], eps)
        with torch.no_grad():
            ok += (model(xb).argmax(1) == y[i:i + bs]).sum().item()
    return ok / len(X)


# ------------------------------------------------------------------ models
def load_standard():
    path = ROOT.parent / "Lab8" / "checkpoints" / "float_models.pt"
    net = baseline()
    if path.exists():
        net.load_state_dict(torch.load(path, weights_only=False)["baseline"])
        print("standard model: Lab 8 baseline checkpoint")
        return Normalized(net).eval()
    raise SystemExit(f"{path} not found: run Lab 8 first")


def train_adversarial(train_d, val_d):
    """Adam, lr 1e-3, batch 128, like Lab 8. Every batch is 50% clean images and 50% FGSM images (eps 0.03)
    made against the current model."""
    path = CK / "adversarial_model.pt"
    if path.exists() and "LAB11_EPOCHS" not in __import__("os").environ:
        m = Normalized(baseline())
        m.net.load_state_dict(torch.load(path))
        print("adversarially trained model loaded from checkpoint")
        return m.eval()
    seed_all(CFG["seed"])
    model = Normalized(baseline())
    opt = torch.optim.Adam(model.parameters(), lr=CFG["train"]["lr"])
    X, y = train_d
    bs, eps, share = CFG["train"]["batch_size"], CFG["fgsm"]["train_eps"], CFG["fgsm"]["clean_share"]
    g = torch.Generator().manual_seed(CFG["seed"])
    t0 = time.perf_counter()
    for ep in range(1, epochs() + 1):
        perm = torch.randperm(len(X), generator=g)
        tot = 0.0
        for i in range(0, len(X), bs):
            idx = perm[i:i + bs]
            xb, yb = X[idx], y[idx]
            k = int(round(len(idx) * share))                       # first k clean, the rest adversarial
            xa = fgsm(model, xb[k:], yb[k:], eps)
            model.train()
            loss = F.cross_entropy(model(torch.cat([xb[:k], xa])), torch.cat([yb[:k], yb[k:]]))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        print(f"adversarial epoch {ep} loss {tot / len(X):.4f}  val acc {accuracy(model, *val_d):.4f}  ({time.perf_counter() - t0:.0f}s)", flush=True)
    if "LAB11_EPOCHS" not in __import__("os").environ:
        torch.save(model.net.state_dict(), path)
    return model.eval()


# ------------------------------------------------------------------ tasks
def task_corruptions(models, test_d):
    X, y = test_d
    C = CFG["corruption"]
    rows = []
    for name, m in models.items():
        for s in C["noise_sigma"]:
            rows.append((name, "Gaussian noise (sigma)", s, acc_under(m, X, y, lambda xb, yb: gaussian_noise(xb, s, 42))))
        for r in C["blur_radius"]:
            rows.append((name, "Blur (radius)", r, acc_under(m, X, y, lambda xb, yb: blur(xb, r))))
        for f in C["brightness"]:
            rows.append((name, "Brightness (factor)", f, acc_under(m, X, y, lambda xb, yb: brightness(xb, f))))
    df = pd.DataFrame(rows, columns=["model", "corruption", "severity", "accuracy"])
    df.round(4).to_csv(RES / "corruption_results.csv", index=False)
    print(df.pivot_table(index=["corruption", "severity"], columns="model", values="accuracy").round(4).to_string())
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for a, c in zip(ax, df.corruption.unique()):
        for name in models:
            d = df[(df.model == name) & (df.corruption == c)]
            a.plot(d.severity, d.accuracy, "o-", label=name)
        a.set_title(c)
        a.set_xlabel("severity")
        a.grid(alpha=0.3)
    ax[0].set_ylabel("test accuracy")
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RES / "corruption_curves.png", dpi=150)
    plt.close(fig)


def task_fgsm(models, test_d):
    X, y = test_d
    rows = [(name, e, acc_fgsm(m, X, y, e)) for name, m in models.items() for e in CFG["fgsm"]["eps"]]
    df = pd.DataFrame(rows, columns=["model", "epsilon", "accuracy"])
    df.round(4).to_csv(RES / "fgsm_results.csv", index=False)
    piv = df.pivot_table(index="epsilon", columns="model", values="accuracy")
    print(piv.round(4).to_string())
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for name in models:
        d = df[df.model == name]
        ax.plot(d.epsilon, d.accuracy, "o-", label=name)
    ax.set_xlabel("FGSM epsilon (pixel scale 0-1)")
    ax.set_ylabel("test accuracy")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RES / "fgsm_curves.png", dpi=150)
    plt.close(fig)
    t = CFG["fgsm"]["train_eps"]
    tr = pd.DataFrame([{"model": n, "clean_accuracy": piv.loc[0, n], f"robust_accuracy_fgsm_eps_{t}": piv.loc[t, n],
                        "robust_accuracy_fgsm_eps_0.1": piv.loc[0.1, n]} for n in models])
    tr.round(4).to_csv(RES / "adversarial_tradeoff.csv", index=False)
    print(tr.round(4).to_string(index=False))


def task_bitflips(model, test_d):
    """Stretch: flip single bits of int8-quantised weights (per-tensor symmetric, scale = max|W| / 127)."""
    X, y = test_d
    n = CFG["bitflip"]["eval_images"]
    Xs, ys = X[:n], y[:n]
    net = model.net
    params = [(k, p) for k, p in net.named_parameters() if p.dim() > 1]
    q, scales = {}, {}
    for k, p in params:
        scales[k] = p.detach().abs().max().item() / 127
        q[k] = torch.round(p.detach() / scales[k]).clamp(-127, 127).to(torch.int8)
    sizes = np.array([q[k].numel() for k, _ in params])
    clean_fp = accuracy(model, Xs, ys)

    def load(qw):
        net.load_state_dict({**net.state_dict(), **{k: qw[k].float() * scales[k] for k in qw}})

    load(q)
    clean_q = accuracy(model, Xs, ys)
    rng = np.random.default_rng(CFG["seed"])
    rows = []
    for bit in range(8):
        accs = []
        for _ in range(CFG["bitflip"]["trials"]):
            qw = {k: v.clone() for k, v in q.items()}
            for _ in range(CFG["bitflip"]["flips_per_trial"]):
                li = rng.choice(len(params), p=sizes / sizes.sum())
                k = params[li][0]
                flat = qw[k].view(-1).view(torch.uint8)
                pos = int(rng.integers(0, flat.numel()))
                flat[pos] = flat[pos] ^ (1 << bit)
            load(qw)
            accs.append(accuracy(model, Xs, ys))
        rows.append({"bit": bit, "meaning": "sign bit (MSB)" if bit == 7 else ("LSB" if bit == 0 else ""),
                     "mean_accuracy": np.mean(accs), "min_accuracy": np.min(accs), "std": np.std(accs)})
    df = pd.DataFrame(rows)
    df.insert(0, "flips_per_trial", CFG["bitflip"]["flips_per_trial"])
    df.round(4).to_csv(RES / "bitflip_results.csv", index=False)
    print(f"float {clean_fp:.4f}  int8 {clean_q:.4f}\n{df.round(4).to_string(index=False)}")
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.bar(df.bit, df.mean_accuracy, yerr=df["std"], color="#4c78a8")
    ax.axhline(clean_q, color="k", ls="--", label=f"int8, no flips ({clean_q:.3f})")
    ax.set_xlabel("flipped bit (7 = sign bit)")
    ax.set_ylabel(f"accuracy after {CFG['bitflip']['flips_per_trial']} random flips")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RES / "bitflip_results.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    train_d, val_d, test_d = load_fmnist()
    std = load_standard()
    adv = train_adversarial(train_d, val_d)
    models = {"standard": std, "adversarially trained": adv}
    for n, m in models.items():
        print(n, "clean test accuracy", round(accuracy(m, *test_d), 4))
    print("\n== 1. corruptions"); task_corruptions(models, test_d)
    print("\n== 2. FGSM"); task_fgsm(models, test_d)
    print("\n== stretch: bit flips (standard model)"); task_bitflips(load_standard(), test_d)
    print("done")
