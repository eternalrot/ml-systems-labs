"""Lab 9: benchmarking and acceleration concepts. Follows protocol.md.

Run:  cd Lab9; python src/lab9.py                      (all steps, about 10-15 minutes)
      python src/lab9.py --steps latency,throughput    (only some steps)
      python src/lab9.py --steps roofline_report       (re-draw the roofline after filling `hardware` in config.yaml)
"""
import argparse
import gc
import json
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
import yaml
from scipy import stats
from torchvision import datasets

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import baseline  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CFG = yaml.safe_load(open(ROOT / "config.yaml"))
RES, MOD = ROOT / "results", ROOT / "models"
RES.mkdir(exist_ok=True)
MOD.mkdir(exist_ok=True)
P = CFG["protocol"]
MAX_THREADS = os.cpu_count()
ONNX_PATH = MOD / "baseline.onnx"


# ------------------------------------------------------------------ setup helpers
def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def cpu_name():
    try:
        import cpuinfo
        return cpuinfo.get_cpu_info().get("brand_raw", platform.processor())
    except Exception:
        return platform.processor()


def load_model():
    path = ROOT.parent / "Lab8" / "checkpoints" / "float_models.pt"
    if not path.exists():
        raise SystemExit(f"{path} not found - run Lab 8 first (python src/lab8.py in Lab8)")
    ck = torch.load(path, weights_only=False)
    m = baseline()
    m.load_state_dict(ck["baseline"])
    return m.eval()


def make_pool():
    """128 fixed test images, selected with seed 42 (normalised like in Lab 8)."""
    ds = datasets.FashionMNIST(root=str((ROOT / CFG["data"]["root"]).resolve()), train=False, download=True)
    g = torch.Generator().manual_seed(CFG["seed"])
    idx = torch.randperm(len(ds), generator=g)[:CFG["data"]["pool_images"]]
    x = ((ds.data[idx].float() / 255 - 0.2860) / 0.3530).unsqueeze(1)
    return x.contiguous()


def ensure_onnx(model, pool):
    if not ONNX_PATH.exists():
        torch.onnx.export(model, torch.randn(1, 1, 28, 28), str(ONNX_PATH), input_names=["image"],
                          output_names=["logits"], dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
                          opset_version=CFG["onnx"]["opset"])
    s = ort_session(1)
    with torch.no_grad():
        ref = model(pool).numpy()
    got = s.run(None, {"image": pool.numpy()})[0]
    diff = float(np.abs(ref - got).max())
    assert diff < CFG["onnx"]["tolerance"], f"ONNX differs from PyTorch by {diff}"
    return diff


def ort_session(threads):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    return ort.InferenceSession(str(ONNX_PATH), so, providers=["CPUExecutionProvider"])


def torch_runner(model, threads):
    torch.set_num_threads(threads)

    def fn(x):
        with torch.no_grad():
            model(x)
    return fn


def ort_runner(threads):
    s = ort_session(threads)
    return lambda x: s.run(None, {"image": x.numpy()})


def time_calls(fn, inputs, warmup, reps):
    """Latencies (ms) of reps timed calls after warmup untimed calls. inputs cycle if shorter than needed."""
    n = len(inputs)
    for i in range(warmup):
        fn(inputs[i % n])
    gc.collect()
    gc.disable()
    ts = []
    try:
        for i in range(reps):
            x = inputs[(warmup + i) % n]
            t0 = time.perf_counter_ns()
            fn(x)
            ts.append((time.perf_counter_ns() - t0) / 1e6)
    finally:
        gc.enable()
    return np.array(ts)


def summary(ts):
    return {"p50_ms": np.percentile(ts, 50), "p95_ms": np.percentile(ts, 95), "p99_ms": np.percentile(ts, 99),
            "mean_ms": ts.mean(), "std_ms": ts.std(ddof=1), "min_ms": ts.min(), "max_ms": ts.max(), "n": len(ts)}


def thread_list():
    return sorted({MAX_THREADS if t == "max" else int(t) for t in CFG["threads"]["counts"]
                   if t == "max" or int(t) <= MAX_THREADS})


# ------------------------------------------------------------------ step: environment
def step_env():
    import psutil
    lines = [f"cpu {cpu_name()}", f"physical_cores {psutil.cpu_count(logical=False)}",
             f"logical_cores {MAX_THREADS}", f"ram_gb {psutil.virtual_memory().total / 2**30:.1f}",
             f"platform {platform.platform()}", f"python {platform.python_version()}", f"torch {torch.__version__}",
             f"onnxruntime {ort.__version__}", f"numpy {np.__version__}"]
    try:
        import codecarbon
        lines.append(f"codecarbon {codecarbon.__version__}")
    except Exception as e:
        lines.append(f"codecarbon not available ({e})")
    b = psutil.sensors_battery()
    lines.append("power " + ("no battery sensor" if b is None else f"plugged_in={b.power_plugged} battery={b.percent}%"))
    try:
        f = psutil.cpu_freq()
        lines.append(f"cpu_freq_mhz current={f.current:.0f} max={f.max:.0f}")
    except Exception:
        pass
    (RES / "environment.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


# ------------------------------------------------------------------ step: single-sample latency + cold start
def cold_child(kind):
    """Runs in a fresh process: times the very first calls without any warm-up."""
    seed_all(CFG["seed"])
    model, pool = load_model(), make_pool()
    fn = torch_runner(model, 1) if kind == "pytorch" else ort_runner(1)
    xs = [pool[i:i + 1] for i in range(CFG["cold_start"]["calls_recorded"])]
    ts = time_calls(fn, xs, 0, len(xs))
    print("COLD_JSON " + json.dumps(ts.tolist()))


def step_latency(model, pool):
    seed_all(CFG["seed"])
    xs = [pool[i:i + 1] for i in range(P["warmup"] + P["repetitions"])]
    rows, raw = [], {}
    for name, fn in [("PyTorch", torch_runner(model, 1)), ("ONNX Runtime", ort_runner(1))]:
        ts = time_calls(fn, xs, P["warmup"], P["repetitions"])
        raw[name] = ts
        rows.append({"runtime": name, "threads": 1, **summary(ts)})
    df = pd.DataFrame(rows).round(4)
    df.to_csv(RES / "latency_single_sample.csv", index=False)
    pd.DataFrame(raw).round(5).to_csv(RES / "latency_single_sample_raw.csv", index=False)
    print(df.to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, (name, ts) in zip(axes, raw.items()):
        ax.hist(ts, bins=30, color="#4c78a8")
        for q, c in [(50, "#2ca02c"), (95, "#ff7f0e"), (99, "#d62728")]:
            v = np.percentile(ts, q)
            ax.axvline(v, color=c, ls="--", label=f"p{q} = {v:.3f} ms")
        ax.set_title(f"{name}, batch 1, 1 thread, n={len(ts)}")
        ax.set_xlabel("latency (ms)")
        ax.set_ylabel("calls")
        ax.legend()
    fig.tight_layout()
    fig.savefig(RES / "latency_histogram.png", dpi=150)
    plt.close(fig)

    # cold start: 5 fresh processes per runtime
    out = {}
    for kind in ["pytorch", "ort"]:
        runs = []
        for _ in range(CFG["cold_start"]["fresh_processes"]):
            r = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--cold-child", kind],
                               capture_output=True, text=True, cwd=str(ROOT))
            line = [l for l in r.stdout.splitlines() if l.startswith("COLD_JSON ")]
            if not line:
                raise SystemExit(f"cold-start child failed:\n{r.stderr[-1500:]}")
            runs.append(json.loads(line[0][len("COLD_JSON "):]))
        out[kind] = np.array(runs)
    steady = {"pytorch": float(np.percentile(raw["PyTorch"], 50)), "ort": float(np.percentile(raw["ONNX Runtime"], 50))}
    cs = []
    for kind, arr in out.items():
        med = np.median(arr, axis=0)
        for i in range(10):
            cs.append({"runtime": kind, "call": i + 1, "median_ms_over_fresh_processes": med[i],
                       "slowdown_vs_steady_p50": med[i] / steady[kind]})
        cs.append({"runtime": kind, "call": "11-110 (median)", "median_ms_over_fresh_processes": float(np.median(med[10:])),
                   "slowdown_vs_steady_p50": float(np.median(med[10:])) / steady[kind]})
    cdf = pd.DataFrame(cs).round(4)
    cdf.to_csv(RES / "cold_start.csv", index=False)
    print(cdf.to_string(index=False))
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for kind, lab, c in [("pytorch", "PyTorch", "#4c78a8"), ("ort", "ONNX Runtime", "#f58518")]:
        ax.plot(range(1, 11), np.median(out[kind], axis=0)[:10], "o-", color=c, label=lab)
        ax.axhline(steady[kind], color=c, ls=":", lw=1)
    ax.set_yscale("log")
    ax.set_xlabel("call number in a fresh process (no warm-up)")
    ax.set_ylabel("latency (ms, log)")
    ax.set_title("Cold start (dotted = steady-state p50)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RES / "cold_start.png", dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ step: throughput vs batch size
def step_throughput(model, pool):
    seed_all(CFG["seed"])
    rows = []
    for name, mk in [("PyTorch", lambda: torch_runner(model, MAX_THREADS)), ("ONNX Runtime", lambda: ort_runner(0))]:
        fn = mk()
        for b in CFG["throughput"]["batch_sizes"]:
            ts = time_calls(fn, [pool[:b]], P["warmup"], P["repetitions"])
            s = summary(ts)
            rows.append({"runtime": name, "batch": b, "p50_ms": s["p50_ms"], "p95_ms": s["p95_ms"],
                         "throughput_img_per_s": b / (s["p50_ms"] / 1e3)})
    df = pd.DataFrame(rows)
    df["gain_vs_previous_batch"] = df.groupby("runtime")["throughput_img_per_s"].pct_change().add(1)
    knees = {}
    for name, g in df.groupby("runtime"):
        g = g.reset_index(drop=True)
        knee = g["batch"].iloc[-1]
        for i in range(1, len(g)):
            if g.loc[i, "gain_vs_previous_batch"] < CFG["throughput"]["knee_gain"]:
                knee = g.loc[i - 1, "batch"]
                break
        knees[name] = int(knee)
    df["stops_improving_at_batch"] = df["runtime"].map(knees)
    df.round(4).to_csv(RES / "throughput_vs_batch.csv", index=False)
    print(df.round(3).to_string(index=False))
    print("knee (last batch size that still gains >= 10 % when doubled):", knees)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for (name, g), c in zip(df.groupby("runtime"), ["#4c78a8", "#f58518"]):
        ax.plot(g["batch"], g["throughput_img_per_s"], "o-", color=c, label=name)
        ax.axvline(knees[name], color=c, ls=":", lw=1)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("batch size")
    ax.set_ylabel("throughput (images/s)")
    ax.set_title(f"Throughput vs batch size, {MAX_THREADS} threads (dotted = knee)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RES / "throughput_vs_batch.png", dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ step: thread scaling
def step_threads(model, pool):
    seed_all(CFG["seed"])
    rows = []
    for b in CFG["threads"]["batch_sizes"]:
        for name in ["PyTorch", "ONNX Runtime"]:
            for t in thread_list():
                fn = torch_runner(model, t) if name == "PyTorch" else ort_runner(t)
                ts = time_calls(fn, [pool[:b]], P["warmup"], P["repetitions"])
                rows.append({"runtime": name, "batch": b, "threads": t, "p50_ms": np.percentile(ts, 50),
                             "p95_ms": np.percentile(ts, 95)})
    torch.set_num_threads(MAX_THREADS)
    df = pd.DataFrame(rows)
    base = df[df.threads == 1].set_index(["runtime", "batch"])["p50_ms"]
    df["speedup"] = [base[(r, b)] / p for r, b, p in zip(df.runtime, df.batch, df.p50_ms)]
    df["efficiency"] = df["speedup"] / df["threads"]
    df.round(4).to_csv(RES / "thread_scaling.csv", index=False)
    print(df.round(3).to_string(index=False))
    fig, axes = plt.subplots(1, len(CFG["threads"]["batch_sizes"]), figsize=(11, 4), sharey=False)
    for ax, b in zip(np.atleast_1d(axes), CFG["threads"]["batch_sizes"]):
        ts_ = thread_list()
        ax.plot(ts_, ts_, "k--", label="ideal linear")
        for name, c in [("PyTorch", "#4c78a8"), ("ONNX Runtime", "#f58518")]:
            g = df[(df.runtime == name) & (df.batch == b)]
            ax.plot(g.threads, g.speedup, "o-", color=c, label=name)
        ax.set_xlabel("threads")
        ax.set_ylabel("speedup vs 1 thread")
        ax.set_title(f"batch {b}")
        ax.legend()
    fig.tight_layout()
    fig.savefig(RES / "thread_scaling.png", dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ step: roofline experiment
def cnn_flops_bytes(model, batch):
    """FLOPs and a lower-bound estimate of memory traffic (weights + inputs and outputs of conv/linear layers)."""
    flops = 2 * model.macs() * batch
    traffic = [0]

    def hook(mod, inp, out):
        traffic[0] += 4 * (inp[0].numel() + out.numel())
    hs = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear))]
    with torch.no_grad():
        model(torch.zeros(batch, 1, 28, 28))
    for h in hs:
        h.remove()
    weight_bytes = 4 * sum(p.numel() for p in model.parameters())
    return flops, traffic[0] + weight_bytes


def step_roofline(model, pool):
    seed_all(CFG["seed"])
    R = CFG["roofline"]
    rows = []
    for t in sorted({1, MAX_THREADS}):
        torch.set_num_threads(t)
        for n in R["matmul_sizes"]:
            reps = P["repetitions_large"] if n >= 2048 else P["repetitions"]
            a, b = torch.randn(n, n), torch.randn(n, n)
            c = torch.empty(n, n)
            ts = time_calls(lambda _: torch.matmul(a, b, out=c), [None], P["warmup"], reps)
            sec = np.median(ts) / 1e3
            flops, byt = 2 * n ** 3, 3 * 4 * n * n
            rows.append({"kind": "matmul", "size": n, "threads": t, "time_ms": sec * 1e3, "flops": flops, "bytes": byt,
                         "gflops": flops / sec / 1e9, "gbs": byt / sec / 1e9, "ai_flop_per_byte": flops / byt})
        for N in R["add_sizes"]:
            reps = P["repetitions_large"] if N >= 2 ** 26 else P["repetitions"]
            a, b = torch.randn(N), torch.randn(N)
            c = torch.empty(N)
            ts = time_calls(lambda _: torch.add(a, b, out=c), [None], P["warmup"], reps)
            sec = np.median(ts) / 1e3
            byt, flops = 3 * 4 * N, N
            rows.append({"kind": "add", "size": N, "threads": t, "time_ms": sec * 1e3, "flops": flops, "bytes": byt,
                         "gflops": flops / sec / 1e9, "gbs": byt / sec / 1e9, "ai_flop_per_byte": flops / byt})
            del a, b, c
    for bs in [1, 128]:
        t = 1 if bs == 1 else MAX_THREADS
        fn = torch_runner(model, t)
        ts = time_calls(fn, [pool[:bs]], P["warmup"], P["repetitions"])
        sec = np.median(ts) / 1e3
        flops, byt = cnn_flops_bytes(model, bs)
        rows.append({"kind": f"cnn_batch{bs}", "size": bs, "threads": t, "time_ms": sec * 1e3, "flops": flops,
                     "bytes": byt, "gflops": flops / sec / 1e9, "gbs": byt / sec / 1e9, "ai_flop_per_byte": flops / byt})
    torch.set_num_threads(MAX_THREADS)
    df = pd.DataFrame(rows)
    df.round(5).to_csv(RES / "roofline_measurements.csv", index=False)
    print(df.round(3).to_string(index=False))
    step_roofline_report()


import psutil
PHYS = psutil.cpu_count(logical=False) or MAX_THREADS


def step_roofline_report():
    """Classify every workload against the CPU peaks (published if filled in config.yaml, else measured ceilings)."""
    df = pd.read_csv(RES / "roofline_measurements.csv")
    H = CFG["hardware"]
    tmax = df[~df.kind.str.startswith("cnn")].threads.max()
    mx = df[(df.threads == tmax) | df.kind.str.startswith("cnn")]
    measured_f = mx[mx.kind == "matmul"].gflops.max()
    big = mx[mx.kind == "add"]
    measured_b = big[big["size"] == big["size"].max()].gbs.max()   # largest array = DRAM, small ones fit in cache
    published = H["peak_gflops_fp32"] is not None and H["peak_bw_gbs"] is not None
    pf = H["peak_gflops_fp32"] if published else measured_f
    pb = H["peak_bw_gbs"] if published else measured_b
    src = f"published peak ({H['cpu_name']}; {H['source']})" if published else "MEASURED ceilings (published peak not filled in)"
    ridge = pf / pb
    out = []
    for _, r in mx.iterrows():
        ai = r.ai_flop_per_byte
        scale = min(r.threads, PHYS) / PHYS          # a 1-thread workload is compared with a 1-core roof
        roof = min(pf * scale, ai * pb)
        out.append({"workload": f"{r.kind} {int(r['size'])}", "threads": int(r.threads), "arith_intensity_flop_per_byte": ai,
                    "achieved_gflops": r.gflops, "achieved_gbs": r.gbs, "roof_gflops": roof,
                    "pct_of_roof": 100 * r.gflops / roof, "pct_of_peak_gflops": 100 * r.gflops / pf,
                    "pct_of_peak_bw": 100 * r.gbs / pb,
                    "classification": "compute-bound" if ai >= ridge else "memory-bound"})
    cdf = pd.DataFrame(out).round(3)
    cdf.to_csv(RES / "roofline_classification.csv", index=False)
    print(f"\nceilings from: {src}\npeak {pf:.1f} GFLOP/s, peak bandwidth {pb:.1f} GB/s, ridge point {ridge:.2f} FLOP/byte")
    print(cdf.to_string(index=False))
    (RES / "roofline_ceilings.txt").write_text(
        f"source {src}\npeak_gflops {pf:.2f}\npeak_bw_gbs {pb:.2f}\nridge_flop_per_byte {ridge:.3f}\n"
        f"measured_best_matmul_gflops {measured_f:.2f}\nmeasured_best_add_gbs {measured_b:.2f}\n")

    fig, ax = plt.subplots(figsize=(7.5, 5))
    xs = np.logspace(-2, 3.5, 200)
    ax.loglog(xs, np.minimum(pf, xs * pb), "k-", lw=2, label=f"roof: {pf:.0f} GFLOP/s, {pb:.0f} GB/s")
    marks = {"matmul": ("o", "#4c78a8"), "add": ("s", "#d62728"), "cnn_batch1": ("^", "#2ca02c"),
             "cnn_batch128": ("v", "#9467bd")}
    seen = set()
    for _, r in mx.iterrows():
        m, c = marks[r.kind]
        ax.loglog(r.ai_flop_per_byte, r.gflops, m, color=c, label=r.kind if r.kind not in seen else None)
        seen.add(r.kind)
    ax.set_xlabel("arithmetic intensity (FLOP/byte)")
    ax.set_ylabel("achieved GFLOP/s")
    ax.set_title(f"Roofline, {MAX_THREADS} threads")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(RES / "roofline.png", dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ step: energy and carbon
def step_energy(model, pool):
    from codecarbon import OfflineEmissionsTracker
    import torch.nn.functional as F
    seed_all(CFG["seed"])
    E = CFG["energy"]
    ds = datasets.FashionMNIST(root=str((ROOT / CFG["data"]["root"]).resolve()), train=True, download=True)
    X = ((ds.data.float() / 255 - 0.2860) / 0.3530).unsqueeze(1)
    y = ds.targets.clone()

    def tracked(label, work):
        tr = OfflineEmissionsTracker(country_iso_code=E["country_iso_code"], measure_power_secs=1, save_to_file=False,
                                     log_level="error", project_name=f"lab9_{label}")
        tr.start()
        t0 = time.perf_counter()
        work()
        dur = time.perf_counter() - t0
        kg = tr.stop()
        d = tr.final_emissions_data
        return {"run": label, "duration_s": dur, "energy_kwh": d.energy_consumed, "emissions_kg_co2eq": kg,
                "cpu_energy_kwh": d.cpu_energy, "ram_energy_kwh": d.ram_energy, "cpu_power_w": d.cpu_power,
                "ram_power_w": d.ram_power, "tracking_mode": d.tracking_mode, "cpu_model": d.cpu_model,
                "country": d.country_iso_code}

    def train_work():
        torch.set_num_threads(MAX_THREADS)
        m = baseline()
        opt = torch.optim.Adam(m.parameters(), lr=1e-3)
        g = torch.Generator().manual_seed(CFG["seed"])
        for _ in range(E["train_epochs"]):
            perm = torch.randperm(len(X), generator=g)
            for i in range(0, len(X), 128):
                idx = perm[i:i + 128]
                loss = F.cross_entropy(m(X[idx]), y[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

    def infer_work():
        fn = torch_runner(model, 1)
        for i in range(E["inference_calls"]):
            fn(pool[i % len(pool):i % len(pool) + 1])

    rows = [tracked(f"training_{E['train_epochs']}_epochs", train_work),
            tracked(f"inference_{E['inference_calls']}_single_sample_calls", infer_work)]
    df = pd.DataFrame(rows)
    full = df.iloc[0].energy_kwh * 10 / E["train_epochs"]
    per_inf = df.iloc[1].energy_kwh / E["inference_calls"]
    extra = {"training_10_epochs_extrapolated_kwh": full, "energy_per_inference_kwh": per_inf,
             "inferences_equal_to_one_10_epoch_training": full / per_inf if per_inf > 0 else float("nan")}
    df.to_csv(RES / "energy_carbon.csv", index=False)
    pd.Series(extra).to_csv(RES / "energy_derived.csv", header=["value"])
    print(df.T.to_string())
    print(pd.Series(extra).to_string())


# ------------------------------------------------------------------ step: PyTorch vs ONNX Runtime
def step_compare(model, pool):
    seed_all(CFG["seed"])
    C = CFG["compare"]
    rows, raw = [], []
    for b in C["batch_sizes"]:
        threads = 1 if b == 1 else MAX_THREADS
        xs = [pool[i:i + 1] for i in range(P["warmup"] + P["repetitions"])] if b == 1 else [pool[:b]]
        runners = {"PyTorch": torch_runner(model, threads), "ONNX Runtime": ort_runner(threads if b == 1 else 0)}
        meds = {k: [] for k in runners}
        for r in range(C["rounds"]):
            order = list(runners) if r % 2 == 0 else list(runners)[::-1]
            for name in order:
                torch.set_num_threads(threads)
                ts = time_calls(runners[name], xs, P["warmup"], P["repetitions"])
                meds[name].append(float(np.median(ts)))
                for t in ts:
                    raw.append({"batch": b, "runtime": name, "round": r, "ms": t})
        a, o = np.array(meds["PyTorch"]), np.array(meds["ONNX Runtime"])
        u, p = stats.mannwhitneyu(a, o, alternative="two-sided")
        slow, fast = (a, o) if a.mean() > o.mean() else (o, a)
        separated = slow.min() > fast.max()
        for name, arr in [("PyTorch", a), ("ONNX Runtime", o)]:
            rows.append({"batch": b, "runtime": name, "threads": threads if (b == 1 or name == "PyTorch") else MAX_THREADS,
                         "round_medians_ms": " ".join(f"{v:.4f}" for v in arr), "mean_of_medians_ms": arr.mean(),
                         "run_to_run_range_pct": 100 * (arr.max() - arr.min()) / arr.mean(),
                         "run_to_run_cv_pct": 100 * arr.std(ddof=1) / arr.mean()})
        ratio = a.mean() / o.mean()
        verdict = ("difference exceeds run-to-run variation" if (separated and p < C["alpha"])
                   else "NOT distinguishable from run-to-run variation")
        rows.append({"batch": b, "runtime": "comparison", "threads": "", "round_medians_ms": "",
                     "mean_of_medians_ms": ratio, "run_to_run_range_pct": float("nan"),
                     "run_to_run_cv_pct": float("nan"), "pytorch_over_onnx_ratio": ratio, "mannwhitney_p": p,
                     "ranges_separated": separated, "verdict": verdict})
    df = pd.DataFrame(rows)
    df.round(5).to_csv(RES / "compare_runtimes.csv", index=False)
    pd.DataFrame(raw).round(5).to_csv(RES / "compare_runtimes_raw.csv", index=False)
    print(df.round(4).to_string(index=False))
    fig, axes = plt.subplots(1, len(C["batch_sizes"]), figsize=(10, 4))
    rd = pd.DataFrame(raw)
    for ax, b in zip(np.atleast_1d(axes), C["batch_sizes"]):
        data = [rd[(rd.batch == b) & (rd.runtime == n)].groupby("round").ms.median().values for n in ["PyTorch", "ONNX Runtime"]]
        ax.boxplot(data, labels=["PyTorch", "ONNX Runtime"])
        for i, d in enumerate(data, 1):
            ax.plot([i] * len(d), d, "o", color="k", alpha=0.6)
        ax.set_ylabel("median latency of a round (ms)")
        ax.set_title(f"batch {b}: {C['rounds']} rounds each")
    fig.tight_layout()
    fig.savefig(RES / "compare_runtimes.png", dpi=150)
    plt.close(fig)


STEPS = ["env", "latency", "throughput", "threads", "roofline", "energy", "compare"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", default=",".join(STEPS))
    ap.add_argument("--cold-child", default=None)
    args = ap.parse_args()
    if args.cold_child:
        cold_child(args.cold_child)
        sys.exit(0)
    seed_all(CFG["seed"])
    steps = args.steps.split(",")
    if steps == ["roofline_report"]:
        step_roofline_report()
        sys.exit(0)
    model, pool = load_model(), make_pool()
    print("ONNX max |diff| vs PyTorch:", ensure_onnx(model, pool))
    for s in steps:
        print(f"\n=== {s} ===", flush=True)
        {"env": step_env, "latency": lambda: step_latency(model, pool), "throughput": lambda: step_throughput(model, pool),
         "threads": lambda: step_threads(model, pool), "roofline": lambda: step_roofline(model, pool),
         "energy": lambda: step_energy(model, pool), "compare": lambda: step_compare(model, pool)}[s]()
    print("done")
