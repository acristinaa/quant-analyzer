# Benchmarking protocol

Every number reported by this project is produced under the rules below. A change to any rule is
recorded in `DECISIONS.md` and invalidates comparisons with results produced before it.

## Data

| Split | Source | Size | Used for |
|---|---|---|---|
| Train | CIFAR-10 train set minus the calibration split | 49,000 | Fine-tuning the FP32 models only |
| Calibration | CIFAR-10 train set, seeded random sample | 1,000 | Collecting activation ranges for static quantization only |
| Test | CIFAR-10 official test set | 10,000 | Every reported accuracy |

The calibration split is drawn from the train set, never the test set. Calibrating on test images
would let the quantizer see the data it is graded on, inflating every quantized accuracy.

## Measurements

| Metric | Definition | Why this definition |
|---|---|---|
| Accuracy | Top-1 on the full test set. | Deterministic; independent of batch size. |
| Latency | Wall-clock time of one inference call at **batch size 1**, inputs on the host, outputs returned to the host. | Batch 1 is the online-serving case, where quantization speedups are least certain. Including host–device copies measures what a caller actually waits for. |
| Throughput | Images per second at **batch size 64**, over all timed batches. | Shows the speedup when hardware is kept busy; on a GPU this can differ sharply from batch-1 latency. |
| Size | Bytes of the serialized model file on disk, reported in MB (10⁶ bytes). | Is what a deployment ships. |

Cross-target comparisons (CPU vs. GPU) use the same ONNX artifact on ONNX Runtime, so only the
execution provider differs. The runtime and execution provider are stored with every measurement.

## Timing procedure

| Parameter | Value | Why |
|---|---|---|
| Clock | `time.perf_counter_ns` | Monotonic, highest available resolution. |
| Warm-up | 50 iterations, discarded | Excludes one-off costs: lazy initialisation, kernel selection, cache warm-up. |
| Timed iterations | 300 (latency), 50 batches (throughput) | Enough samples for a stable p95. |
| Repeats | 3 per configuration | Measures run-to-run variability instead of assuming it is zero. |
| Run order | Configurations shuffled with a fixed seed, independently per repeat | Prevents slow drift (thermal, noisy neighbours) from always penalising the same configuration. |
| CPU threads | Fixed to the number of physical cores, for PyTorch and ONNX Runtime | Thread count changes CPU latency more than some quantization schemes do; it must not vary between configurations. |
| Seeds | `0` for data splits, run order, and all libraries | Makes every run repeatable. |

Per repeat, the p50 and p95 of the timed iterations are stored, along with every raw timing.
Reported values are the median across the 3 repeats, with the min–max range as error bars.
Medians are used over means because a single scheduler hiccup shifts a mean but not a median.

## Validity checks

A configuration's results are excluded and the reason recorded if any check fails.

1. The FP32 ONNX export matches the FP32 PyTorch model's test accuracy within 0.1 percentage points.
   A larger gap means the export is wrong, and every quantized result built on it is meaningless.
2. Accuracy is identical across the 3 repeats. Inference on fixed inputs is deterministic, so any
   difference indicates a bug.
3. The GPU execution provider actually used is the one requested. ONNX Runtime silently falls back
   to CPU for unsupported operators, which would make a "GPU" number a CPU number.

## Environment

All reported numbers come from one Google Colab session on an NVIDIA L4 runtime. Each run stores
the CPU model, physical core count, GPU model, driver and CUDA versions, and the versions of
PyTorch, ONNX, and ONNX Runtime. Nothing else runs in the session while timing.

**Known limitation.** Colab's CPU is virtualised and shared, and GPU clocks are not locked. Warm-up,
shuffled run order, and three repeats reduce the effect; the reported min–max range makes the
remainder visible rather than hiding it.