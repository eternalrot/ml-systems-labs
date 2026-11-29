# Benchmark protocol (written before any measurement)

**Student:** Pavlo Budko (72591) · Lab 9 · protocol version 1 · every number below is also in `config.yaml`

## 1. Question
How fast is single-sample inference of the Fashion-MNIST baseline CNN (Lab 7/8, 1 030 346 parameters, fp32) on my laptop CPU, how does it scale with batch size and threads, is it compute-bound or memory-bound, and is ONNX Runtime really faster than PyTorch?

## 2. Workload
- Model: the baseline CNN from `Lab8/checkpoints/float_models.pt`, `eval()`, `torch.no_grad()`, fp32. The ONNX file is exported from the same weights (opset 17) and checked against PyTorch (max difference < 1e-4) before it is timed.
- Input: 128 fixed Fashion-MNIST test images picked with seed 42. Single-sample runs use one image per call (batch 1, shape 1x1x28x28); the images differ between repetitions so a single cached input is not measured.
- Timed region: model call only (no data loading, no printing). PyTorch: `model(x)`. ONNX Runtime: `session.run(None, {"image": x.numpy()})`.

## 3. Metrics
- Latency of one call in milliseconds: p50, p95, p99, mean, std, min, max.
- Throughput = batch size / median latency (images per second).
- Achieved FLOP/s = 2·n³ / time (matmul) and achieved memory bandwidth = 3·4·N bytes / time (element-wise add of N floats: two reads and one write of 4 bytes).
- Energy (kWh) and emissions (kg CO2eq) with CodeCarbon, as estimates.

## 4. Checklist (Reddi Ch. 12.4 benchmark components)
| item | decision |
|---|---|
| Task and dataset | image classification, Fashion-MNIST test images |
| Model | baseline CNN, fp32, same weights for both runtimes |
| Metric | latency percentiles, throughput; accuracy is not re-measured (done in Lab 8: 0.9152) |
| Execution | inference only, one process, timer `time.perf_counter_ns`, garbage collection disabled inside the timed loop |
| Warm-up | **10** untimed calls before measuring (not counted) |
| Repetitions | **100** timed calls per configuration (30 for 2048² matmul and for the 2^26 add, because one call is slow) |
| Seed | **42** (Python, NumPy, PyTorch, input selection) |
| Variation | cold start measured separately in 5 fresh processes; PyTorch vs ONNX Runtime compared over 5 independent rounds |
| Report | percentiles and scaling plots, not a single number; limits stated |

## 5. Controlled conditions
- Laptop plugged in, power mode "Best performance", all other applications closed (browser, IDE, Teams), no downloads or antivirus scans started by me during the run. The IDE terminal runs the script. I do **not** control background Windows services or thermal throttling, so I report the spread, not only the median.
- Single-sample latency: 1 thread for both runtimes (`torch.set_num_threads(1)`, ONNX Runtime `intra_op_num_threads=1`), which removes thread-scheduling noise and matches Lab 8.
- Throughput, roofline and energy: all logical CPUs (the thread study varies them explicitly: 1, 2, 4, 8, max).
- Software and hardware recorded in `results/environment.txt`: CPU model, physical/logical cores, RAM, power state, Python, torch, onnxruntime, codecarbon versions.

## 6. Experiments (map to the lab tasks)
1. **Single-sample latency**: 10 warm-up + 100 repetitions, p50/p95/p99, histogram. Cold start: first 10 calls with no warm-up, in 5 fresh processes, compared with the steady-state p50.
2. **Throughput vs batch size** 1, 2, 4, 8, 16, 32, 64, 128. "Stops improving" = doubling the batch gains less than 10% throughput.
3. **Threads** 1, 2, 4, 8, max at batch 1 and batch 128, speedup against ideal linear speedup.
4. **Roofline**: matmul n = 128 … 2048, element-wise add with N = 2^16 … 2^26 floats, the CNN at batch 1 and 128. Classified with published CPU peak FLOP/s and bandwidth, filled in after the run from the vendor specification.
5. **Energy and carbon**: CodeCarbon (offline mode, Poland grid factor) around 2 training epochs and 20 000 single-sample inferences.
6. **PyTorch vs ONNX Runtime**: 5 rounds per runtime, order alternates each round, same inputs and same 10/100 protocol, at batch 1 (1 thread) and batch 128 (all threads).

## 7. Decision rule for the comparison (fixed in advance)
The difference between runtimes counts as real only if (a) the ranges of the 5 round medians do not overlap and (b) a Mann-Whitney U test on the 5 vs 5 round medians gives p < 0.05. Otherwise I report "not distinguishable from run-to-run variation". The run-to-run variation is the range of round medians divided by their mean.

## 8. Expectations written before measuring (to be checked, not to be tuned to)
- p99 clearly above p50 (OS scheduling), a long right tail, and the first call(s) much slower than the steady state.
- Throughput rises with batch size and flattens somewhere between batch 16 and 64.
- Thread speedup is below the ideal line, and worse at batch 1 than at batch 128.
- Large matmul is compute-bound, the element-wise add is memory-bound, the CNN at batch 1 is closer to memory-bound than at batch 128.
- ONNX Runtime is faster than PyTorch eager for this small model (Lab 8: about 2.5x at batch 1).
- One training run costs far more energy than one inference, but inference adds up over many requests.

## 9. Known limitations
- A shared laptop, Windows scheduler and turbo/thermal behaviour add noise that I cannot remove.
- CodeCarbon on Windows usually has no power counter, so it estimates CPU power from the CPU model and load; results are estimates, not measurements.
- 100 repetitions give a stable median but a rough p99 (one or two samples define it).
