# Lab 9: Benchmarking and acceleration concepts

**Student:** Pavlo Budko (72591) · seed 42 · Intel Core i5-14400F (6 P-cores + 4 E-cores, 16 threads), 32 GB RAM, Windows 10, Python 3.11.8, torch 2.3.1+cpu, onnxruntime 1.18.0, codecarbon 2.4.2

## 1. Goal
Benchmark single-sample inference of the Fashion-MNIST baseline CNN (1.03 M parameters, fp32) with a protocol written before measuring (`protocol.md`): latency percentiles, throughput and thread scaling, a roofline classification, an energy estimate, and a fair PyTorch vs ONNX Runtime comparison.

## 2. Method
Protocol: 10 warm-up calls, 100 repetitions, seed 42, fixed test images, 1 thread for single-sample latency. Cold start was measured in 5 fresh processes. The runtime comparison used 5 rounds per runtime with alternating order and a Mann-Whitney test on the round medians (rule fixed in the protocol). Code: `src/lab9.py`, numbers: `results/`. I could not control background Windows services, so I report spread, not only medians.

## 3. Results

**Single-sample latency** (batch 1, 1 thread, `results/latency_histogram.png`):

| runtime | p50 ms | p95 ms | p99 ms | max ms |
|---|---|---|---|---|
| PyTorch | 0.291 | 0.357 | 0.593 | 0.814 |
| ONNX Runtime | 0.107 | 0.150 | 0.203 | 0.334 |

**Cold start** (first calls in a fresh process, no warm-up): PyTorch first call 2.35 ms (8x the steady p50), second 0.53 ms, then about 0.45 ms. ONNX Runtime first call 0.53 ms (4.9x), second 0.27 ms, third is already near steady state. Calls in fresh processes stayed about 1.3-1.4x above the p50 of the main run, so the steady state differs a bit between processes.

**Throughput vs batch size** (16 threads, images/s, `results/throughput_vs_batch.png`):

| batch | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|---|---|
| PyTorch | 2362 | 1875 | 4033 | 9669 | 15692 | 15234 | 17573 | 21074 |
| ONNX Runtime | 14556 | 26350 | 32841 | 59150 | 73260 | 83193 | 90883 | 100188 |

Both reach 80% of their best throughput by batch 64 (PyTorch) and batch 32 (ONNX Runtime). After that every doubling gains only 10-20%. The automatic "stops improving" column in the CSV says batch 1 for PyTorch only because batch 2 was a noisy dip, so I use the numbers above.

**Thread scaling** (speedup vs 1 thread, `results/thread_scaling.png`):

| runtime, batch | 2 threads | 4 | 8 | 16 |
|---|---|---|---|---|
| PyTorch, batch 1 | 0.75 | 0.77 | 0.68 | 0.62 |
| ONNX Runtime, batch 1 | 1.86 | 2.33 | 2.34 | 1.75 |
| PyTorch, batch 128 | 1.88 | 2.78 | 3.82 | 5.16 |
| ONNX Runtime, batch 128 | 1.95 | 3.24 | 4.74 | 5.09 |

**Roofline** (`results/roofline.png`). Published peaks: 1126 GFLOP/s FP32 (computed from Intel's frequencies and AVX2 FMA width, a theoretical all-core turbo number) and 76.8 GB/s dual-channel memory (Intel ARK). Ridge point 14.7 FLOP/byte.

| workload | FLOP/byte | achieved | % of roof | class |
|---|---|---|---|---|
| matmul 128 | 21 | 99 GFLOP/s | 9% | compute-bound |
| matmul 512 | 85 | 651 GFLOP/s | 58% | compute-bound |
| matmul 2048 | 341 | 765 GFLOP/s | 68% | compute-bound |
| add, 2^26 floats (DRAM) | 0.083 | 69.5 GB/s | 90% | memory-bound |
| CNN batch 1 (1 thread) | 1.4 | 16 GFLOP/s | 15% | memory-bound |
| CNN batch 128 | 37 | 194 GFLOP/s | 17% | compute-bound by intensity, far from peak |

Small adds (up to 2^22 floats) show 100-370 GB/s, above DRAM peak, because the arrays fit in cache. The CNN's memory traffic is a lower-bound estimate (weights plus inputs and outputs of conv/linear layers).

**Energy and carbon** (CodeCarbon, Poland grid, estimate):

| run | time | energy | CO2eq |
|---|---|---|---|
| training, 2 epochs | 16.4 s | 0.418 Wh | 0.26 g |
| 20 000 single-sample inferences | 6.3 s | 0.150 Wh | 0.095 g |

Scaled to the full 10-epoch training: about 2.1 Wh. One inference costs about 7.5 µWh, so one training run equals about 278 000 inferences. These are estimates: on Windows CodeCarbon has no power counter, so it assumes a fixed CPU power (42.5 W for this CPU model) and RAM power (11.9 W) and multiplies by time. It does not see real load, turbo, the GPU-less idle draw of the rest of the PC or the real grid mix at that moment.

**PyTorch vs ONNX Runtime** (5 rounds each, `results/compare_runtimes.csv`):

| batch | PyTorch ms | ONNX RT ms | ratio | run-to-run range | Mann-Whitney p | verdict |
|---|---|---|---|---|---|---|
| 1 (1 thread) | 0.292 | 0.108 | 2.7x | 7% / 11% | 0.0079 | exceeds variation |
| 128 (16 threads) | 3.80 | 1.28 | 3.0x | 3% / 4% | 0.0079 | exceeds variation |

## 4. Conclusions
1. For this small CNN a single image takes about 0.3 ms in PyTorch and 0.1 ms in ONNX Runtime, so p50 alone is not the whole story: p99 is about 2x the p50, and the very first call is 4-8x slower than later ones. If a service handles one request at a time, it should do a warm-up call at start, and a "single run" number would have been wrong.
2. More threads do not help every workload. At batch 1 PyTorch got slower with more threads (0.62x at 16), and ONNX Runtime peaked at 4-8 threads. At batch 128 both scale to about 5x on 16 threads, which is far from the ideal 16x (the CPU has only 10 physical cores, 6 of them fast). Throughput also flattens after batch 32-64, so a bigger batch is useful only up to a point and costs latency.
3. The roofline shows why: big matmuls are compute-bound and reach 68% of the theoretical peak, the add is memory-bound and reaches 90% of the memory bandwidth, and my CNN uses only 15-17% of the roof, so it is limited by overhead and small kernels, not by the hardware. ONNX Runtime is 2.7-3x faster than PyTorch and the difference is much larger than the run-to-run variation (3-11%), so it is real for this model on this PC. The energy numbers are only estimates, but they show that training is a big one-time cost (about 278 000 inferences) while inference is tiny per call and adds up with traffic.

## 5. Limits
Everything was measured on one desktop CPU (6 P-cores + 4 E-cores), which makes thread results uneven. The published FLOP/s peak is my calculation from Intel's frequencies and cannot be sustained on all cores in practice, so the percentages of peak are lower bounds of efficiency. p99 comes from 100 samples, so it is rough. CodeCarbon values are estimates, not measured power.
