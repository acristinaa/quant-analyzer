# Requirements

**Priority (MoSCoW).** *Must*: the agreed success criterion fails without it. *Should*: promised
in the exposé, first to go if time runs out. *Could*: stretch goal.

**Source.** *E*: the exposé, the scope agreed *S*: confirmed with the
supervisor during the project (`DECISIONS.md`). *D*: derived, an engineering necessity the
exposé implies

## Functional requirements

| ID | Requirement | Prio | Src | Met when |
|---|---|---|---|---|
| FR1 | Accept a model as a checkpoint written by `qia train`, PyTorch weights for a named built-in architecture, or an ONNX file from any source. | Must | E | Each form resolves to an FP32 ONNX file that runs; PyTorch files are only ever read as weights |
| FR2 | Accept a dataset as `cifar10` or a labelled image directory (one subfolder per class). | Must | E | `qia run --dataset <dir>` completes on a directory the code has never seen. |
| FR3 | Split the data into calibration and test sets that are disjoint and seeded. Calibration never uses test data. | Must | D | Unit test asserts the index sets are disjoint and identical across two calls with the same seed. |
| FR4 | Apply these PTQ configurations against an FP32 baseline: static per-tensor, static per-channel, dynamic. | Must | E | Each configuration produces a quantized model whose outputs have the expected shape. |
| FR5 | Make the calibration method selectable: min-max and entropy. | Must | E | Both methods run for the static configurations and give different quantized models (`tests/test_calibration.py`) |
| FR6 | Benchmark on the CPU and the GPU of the machine running the tool. An unavailable target is skipped and the reason recorded, not raised as a crash. | Must | E | A run on a GPU-less machine finishes and stores the skip reason. |
| FR7 | Measure top-1 accuracy, latency (p50 and p95), throughput (images/s), and model size. | Must | E | All four appear for every stored measurement. |
| FR8 | Persist every measurement with its full configuration, git commit, library versions, host description, and raw per-iteration timings. | Must | D | Any stored number can be traced to the exact config and commit that produced it. |
| FR9 | Plot accuracy against latency per target with the Pareto frontier marked, and size reduction per configuration. | Must | E | Both plots are generated from the stored results alone. |
| FR10 | Provide `qia demo`: one model, two configurations, real plot. | Should | D | Finishes in under 2 minutes on a laptop CPU. |
| FR11 | Benchmark on an external edge device (e.g. Raspberry Pi). | Could | E | — |

**Note on FR4.** Dynamic quantization computes activation scales while the model runs, using
integer operators (`DynamicQuantizeLinear`, `ConvInteger`) that TensorRT does not execute. It is
therefore measured on the CPU target only.

## Non-functional requirements

| ID | Requirement | Met when |
|---|---|---|
| NFR1 | **Reproducibility.** The same config, commit, and machine give the same accuracy; latency variability is reported, not hidden. | Accuracy is identical across repeats; each latency result stores its spread across repeats. |
| NFR2 | **Security.** Model files are never unpickled with code execution. `.pt` files load with `weights_only=True`; ONNX files are size-checked before parsing, must not reference separate weight files, and must pass `onnx.checker`. | A test shows a pickle that executes code is rejected without running|
| NFR3 | **Extensibility.** Adding a built-in model or a PTQ configuration is one registry entry, with no change to harness or storage code. | MobileNetV2 is added this way. |
| NFR4 | **Testability.** The full pipeline runs in CI on CPU with a tiny model and 20 images. | The integration test passes in under 60 s on every push. |
| NFR5 | **Benchmark integrity.** Development happens on macOS (arm64); every reported number comes from one Linux x86-64 machine with an NVIDIA GPU of compute capability ≥ 7.5. | Results contain a single host fingerprint per study. |

## Constraints and decisions

| ID | Decision | Why | Source |
|---|---|---|---|
| C1 | CPU and GPU targets are on the same machine. External devices are a stretch goal. | Targets on different machines would mix up the effect of the processor with the effect of the host. | E |
| C2 | Models are ResNet-18 and MobileNetV2. The small transformer named in the exposé is not included. | The exposé requires two to three architectures. Two CNNs with very different layer types (standard vs. depthwise convolutions) meet that and give a strong contrast. | E |
| C3 | Arbitrary user models are accepted as ONNX only; PyTorch files only as weights for a built-in architecture. | `weights_only=True` loads tensors, not code, so a `.pt` file cannot carry its own architecture safely. ONNX stores graph and weights as data | D, S |
| C4 | Benchmarks run in Google Colab on an NVIDIA L4 GPU; the Mac is never a benchmark target. | The GPU type can be chosen explicitly, and the L4 (compute capability 8.9) has INT8 tensor cores. Apple Silicon has no INT8 GPU path, so it cannot host the same-machine comparison | D, S |
| C5 | The whole study runs within one Colab session. | Colab VMs are not guaranteed to be identical between sessions; one session means one host for every compared number. | D |
| C6 | The GPU target runs on ONNX Runtime's TensorRT execution provider, not its CUDA provider. | ONNX Runtime executes INT8 on the GPU through TensorRT; the CUDA provider would run the model without using the INT8 tensor cores. | D |
| C7 | Each target gets its own INT8 format, produced from the same FP32 export and calibration: U8S8 for the CPU, S8S8 for TensorRT. | TensorRT accepts only S8S8; on the CPU, the S8S8 file ran 2.2× slower than FP32 while U8S8 ran 2.6× faster (GPU spike, `DECISIONS.md`) | D, S |
| C8 | All quantization uses ONNX Runtime; PyTorch's quantization APIs are not used. | One toolchain produces every configuration for both targets. PyTorch's eager and FX graph mode quantization are being phased out. | D |

## Out of scope

Quantization-aware training, precisions other than INT8 (e.g. FP16, INT4), non-image tasks, and
more than one dataset in the core study.
