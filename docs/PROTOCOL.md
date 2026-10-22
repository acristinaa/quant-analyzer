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

## Targets

| Target | Execution provider | INT8 format | ONNX Runtime graph optimizations |
|---|---|---|---|
| CPU | `CPUExecutionProvider` | U8S8: unsigned 8-bit activations, signed symmetric 8-bit weights | All enabled |
| GPU | `TensorrtExecutionProvider`, with the CPU as fallback only | S8S8: signed symmetric 8-bit activations and weights; biases kept in FP32 | Disabled |

Every model is exported once to FP32 ONNX. Both INT8 formats are produced from that export with
the same calibration images, calibration method, and granularity (per-tensor or per-channel), so
they differ only in the number format each runtime executes natively. A single format for both
targets was measured and rejected: the S8S8 file TensorRT requires ran 2.2× slower than FP32 on
the CPU (`DECISIONS.md`, 2026-10-20).

Graph optimizations differ per target because the runtimes differ. On the CPU, ONNX Runtime's
rewrites are what fuse quantize, convolve, and dequantize steps into integer kernels. On the GPU,
TensorRT optimizes the whole graph when it compiles the engine, and ONNX Runtime's rewrites moved
nodes out of TensorRT onto the CPU.

FP32 and INT8 on the same target use identical session settings, and speedups are reported
within a target only. The TensorRT engine is compiled for batch sizes 1 to 100, so no batch size
in this protocol triggers recompilation inside a timed region. Dynamic quantization is measured on
the CPU only (`REQUIREMENTS.md`, FR4).

## Measurements

| Metric | Definition | Why this definition |
|---|---|---|
| Accuracy | Top-1 on the full test set, evaluated in batches of 100. | Deterministic; independent of batch size. |
| Latency | Wall-clock time of one inference call at **batch size 1**, inputs on the host, outputs returned to the host. | Batch 1 is the online-serving case, where quantization speedups are least certain. Including host–device copies measures what a caller actually waits for. |
| Throughput | Images per second at **batch size 64**, over all timed batches. | Shows the speedup when hardware is kept busy; on a GPU this can differ sharply from batch-1 latency. |
| Size | CPU: bytes of the ONNX file. GPU: bytes of the compiled TensorRT engine. Reported in MB (10⁶ bytes). | Each is what that target deploys. On the GPU, the engine, not the ONNX file, holds the weights in their final precision. |

## Timing procedure

| Parameter | Value | Why |
|---|---|---|
| Clock | `time.perf_counter_ns` | Monotonic, highest available resolution. |
| Warm-up | 50 iterations, discarded | Excludes one-off costs: lazy initialisation, kernel selection, cache warm-up. |
| Timed iterations | 300 (latency), 50 batches (throughput) | Enough samples for a stable p95. |
| Repeats | 3 per configuration | Measures run-to-run variability instead of assuming it is zero. |
| Run order | Configurations shuffled with a fixed seed, independently per repeat | Prevents slow drift (thermal, noisy neighbours) from always penalising the same configuration. |
| CPU threads | ONNX Runtime intra-op threads fixed to the number of physical cores | Thread count changes CPU latency more than some quantization schemes do; it must not vary between configurations. |
| Seeds | `0` for data splits, run order, and training | Makes every run repeatable. |

Per repeat, the p50 and p95 of the timed iterations are stored, along with every raw timing.
Reported values are the median across the 3 repeats, with the min–max range as error bars.
Medians are used over means because a single scheduler hiccup shifts a mean but not a median.

## Validity checks

A configuration's results are excluded and the reason recorded if any check fails.

1. The FP32 ONNX export matches the FP32 PyTorch model's test accuracy within 0.1 percentage points.
   A larger gap means the export is wrong, and every quantized result built on it is meaningless.
2. Accuracy is identical across the 3 repeats. Inference on fixed inputs is deterministic, so any
   difference indicates a bug.
3. Every node runs on the requested execution provider, as recorded by ONNX Runtime's profiler.
   ONNX Runtime silently moves nodes a provider rejects to the CPU, which would make a "GPU" number
   partly a CPU number.

## Environment

All reported numbers come from one Google Colab session on an NVIDIA L4 runtime, using ONNX
Runtime with the TensorRT major version it was built against (TensorRT 10 for ONNX Runtime 1.31).
Each run stores the CPU model, physical core count, GPU model, driver and CUDA versions, and the
versions of PyTorch, ONNX, ONNX Runtime, and TensorRT. Nothing else runs in the session while
timing.

**Known limitation.** Colab's CPU is virtualised and shared, and GPU clocks are not locked. Warm-up,
shuffled run order, and three repeats reduce the effect; the reported min–max range makes the
remainder visible rather than hiding it.