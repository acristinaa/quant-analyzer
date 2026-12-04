# Decision log

Retrospective record of decisions and why they were made. Append-only; dated
entries. Not a roadmap — it describes what was decided, not what is planned.

---

## 2026-09-04 — Lint configuration for `scripts/check_environment.py`

`scripts/check_environment.py` is an operator diagnostic run once on a candidate
benchmark machine, not package code. Two lint decisions:

- **PLR2004 (magic value) was fixed, not ignored.** The compute-capability
  threshold for INT8 tensor cores is now a module-level constant
  `MIN_COMPUTE_CAPABILITY_INT8 = 7` with the explanation attached to the
  constant. A named constant cannot drift from its value the way a trailing
  comment can.
- **PLC0415, PLR0912, PLR0915 are ignored for this one file** via
  `per-file-ignores`. The lazy imports are deliberate — they let the script
  probe optional dependencies (`torch`, `onnxruntime`) and report their absence
  instead of crashing on import. `main()` is a linear top-to-bottom checklist
  (system → torch/GPU → quant backends → ONNX Runtime → verdict); splitting it
  into five helpers would spread the same branches across more plumbing without
  reducing them. All other rules remain active on the file.

## 2026-10-20 — FP32 baseline trained locally, benchmarked remotely

**Decision.** ResNet-18 is trained on the development Mac (Apple GPU, MPS backend), not on the
benchmark machine

**Why.** Training is the most compute-heavy step and produces an input, not a reported number.
Every reported accuracy, including FP32, is re-measured on the benchmark machine with the same
checkpoint (NFR5). Training on Colab would spend compute units without changing any result

**Result.** `qia train --model resnet18 --epochs 30 --seed 0`: 93.86 % test accuracy (target
≥ 92 %), 36 min. Checkpoint `resnet18_seed0.pt`, SHA-256
`85a186c5e36c54658130da17ad848e73405260d459a7c99dc89c11057459e8f7`

**Limitation.** Training on MPS is not bit-for-bit reproducible: rerunning with the same seed
gives a similar accuracy, not identical weights. The SHA-256 identifies the exact checkpoint all
results were produced from

## 2026-10-20

## Harness deferred from PR 5 to PR 10

**Decision.** PR 5 contains only the timing procedure (`latency.py`); the benchmark harness
moves to PR 10, alongside the results store and `qia run`

**Why.** The harness orchestrates quantization configurations, targets, and storage, none of
which existed yet. Written first, it would have encoded guesses about their interfaces and
been rewritten once they existed

## GPU spike: INT8 on the GPU works through TensorRT

**Question.** Can INT8 models run, and run faster, on the benchmark machine's GPU? This was the
plan's end-of-week-1 decision gate, with a CPU-only fallback if not.

**Result.** Yes. Branch `spike/gpu-int8` (unmerged) holds the notebook. ResNet-18 on a Colab L4,
ONNX Runtime 1.31, single runs without repeats, so these numbers are not results:

| GPU, TensorRT | FP32 | INT8 |
|---|---|---|
| Latency, batch 1 | 1.285 ms | 0.408 ms |
| Throughput, batch 64 | 18,180 img/s | 72,497 img/s |
| Accuracy | 0.9387 | 0.9395 |
| Engine size | 44.9 MB | 11.7 MB |

**Conditions found.** Each one silently produced wrong or misleading numbers until it was fixed:
1. The TensorRT provider loads only with TensorRT 10. With TensorRT 11 installed, ONNX Runtime fell
   back to the CPU and reported no error on the result.
2. With ONNX Runtime's graph optimizations on, 21 `DequantizeLinear` nodes ran on the CPU and were
   copied to the GPU on every call. Disabling them for GPU sessions put the whole graph into one
   TensorRT engine. FP32 speed was unaffected by the setting (1.289 vs. 1.285 ms), so the INT8
   gain comes from quantization, not from the setting.
3. Biases are kept in FP32, which removes the 32-bit integer conversions TensorRT does not accept.
   Whether this is still required once optimizations are disabled was not isolated.

**CPU finding.** The S8S8 file TensorRT requires ran 2.2× slower than FP32 on the CPU: only 9 of 20
convolutions became integer kernels, and the rest ran in FP32 with conversions around them. A U8S8
file ran 2.6× faster than FP32 at batch 1 and 3.4× faster at batch 64, with all 20 convolutions as
integer kernels. The CPU supports fast INT8 (`avx512_vnni`), so the format, not the hardware,
decided the result.

**Consequences.** The CPU-only fallback is not needed. Each target gets its own INT8 format from
the same calibration (`REQUIREMENTS.md` C6, C7), and `PROTOCOL.md` now specifies per-target
providers, formats, and graph-optimization settings.

## 2026-10-22

 All quantization through ONNX Runtime; PyTorch path dropped

**Decision.** The plan's PyTorch quantization PR (FX graph mode, `fbgemm`) is dropped. The PyTorch
and ONNX quantization PRs become one ONNX Runtime quantization PR.

**Why.** The spike showed ONNX Runtime delivers fast, correct INT8 on the CPU, so a second CPU
runtime would add code and tests without answering a research question. One toolchain also
produces every configuration for both targets. PyTorch's eager and FX graph mode quantization are
being phased out, which would have needed defending.

**Consequence.** Dynamic quantization is measured on the CPU only, because TensorRT does not
execute its runtime integer operators.

## Legacy TorchScript ONNX exporter kept

**Decision.** Models are exported with `torch.onnx.export(..., dynamo=False)`, PyTorch's legacy
exporter, despite its deprecation warning. The warning is left visible, not suppressed

**Why.** The GPU spike validated this exporter's output end to end: one TensorRT engine, integer
kernels on the CPU, accuracy matching PyTorch. The newer exporter produces a differently
structured graph, so switching would invalidate those findings. Unlike PyTorch's quantization
APIs, the exporter is a one-time conversion whose output is checked (validity check 1)

**Revisit when** the legacy exporter is removed: switch to `dynamo=True` and repeat the
placement checks

## 2026-10-26 — changes on confirmed benchmark machine, INT8 formats and model input

**Asked.** Whether a cloud instance is acceptable as the benchmark machine (C4), whether each
target may get its own INT8 format (C7), and whether external models may be restricted to ONNX,
with PyTorch files only as weights for built-in models (C3)

**Answer.** All three accepted. On C4, the supervisor asked why Colab, since notebooks and source
code integrate awkwardly. The notebook holds no code: it installs the package from the
repository, runs one command and downloads the results. On C3, the supervisor asked for the
submission to document the restriction as a security trade-off

**Consequences.** The Project Discussion document's security section presents C3 as a security
trade-off. The README shows the Colab notebook as a thin runner of the command-line tool

## 26.10.2026 — MobileNetV2 added as a single registry entry; baseline trained

**Result.** MobileNetV2 needed one registry entry and no other change: the CLI, model tests,
loader and quantization picked it up automatically (NFR3). `qia train --model mobilenet_v2
--epochs 30 --seed 0` on the Mac: 92.67 % test accuracy against a target of ≥ 90 % set before
training, 39 min. Checkpoint `mobilenet_v2_seed0.pt`, SHA-256
`23d371be727112926527e43fb52dfa43b7e0c3dae6021e7341045aedbaa2424b`.

**Adaptation.** The ImageNet version shrinks its input 32-fold, leaving a 32x32 image as a single
pixel before the classifier. The first convolution and the first 24-channel stage run at stride 1
instead, shrinking 8-fold to a 4x4 feature map.

**Target rationale.** MobileNetV2 reaches around 92–94 % on CIFAR-10 with long schedules; the
target allowed for this project's 30-epoch schedule.

## 2026-11-16 — benchmark run on Colab

**Run.** Commit `3336438`, Google Colab with an NVIDIA L4 and an Intel Xeon @ 2.20 GHz
(6 physical cores), ONNX Runtime 1.32.0, TensorRT 10.16.1.11, PyTorch 2.14.1 on CUDA 13. Both
models, FP32 and five quantization configurations, CPU and GPU, three repeats: 66 measurements
in 44 minutes, in one session. All 66 passed the three validity checks; dynamic quantization was
skipped on the GPU by design. The database (`run_id` 1) stays outside git; exact package
versions are in `results/pip-freeze-colab.txt`

**Environment change since the spike.** Colab moved from ONNX Runtime 1.31 (CUDA 12) to 1.32
(CUDA 13) between October and this run. A check run on 500 images confirmed that TensorRT 10
still ran every GPU node, and reproduced the spike's GPU numbers within 3 %.

**Lessons.** TensorRT's libraries are not on the loader path of a separate process, so the runner
sets `LD_LIBRARY_PATH` before calling `qia`. The runtime's disk is deleted on disconnect; the
log was not copied in time and was restored from the notebook output, and the runner notebook
now copies it to Drive with the other files

## 2026-11-16 why per-tensor did not hurt MobileNetV2

Static per-tensor lost at most 0.3 points on MobileNetV2, although depthwise convolutions are the textbook case where per-tensor weight quantization fails

Nagel et al. (2019) show per-tensor quantization dropping MobileNetV2 on ImageNet to near-chance accuracy, because channel ranges in its depthwise layers differ widely once batch norm is folded in

Measured with `qia weights` on both trained checkpoints, with batch norm folded into each convolution as ONNX Runtime does before quantizing, per-layer values in `results/weights_resnet18.csv` and `results/weights_mobilenet_v2.csv`

| Model, layers | Count | Largest range ratio | Median SQNR per-tensor | Median SQNR per-channel |
|---|---|---|---|---|
| ResNet-18, regular | 20 | 6.6 | 34.6 dB | 41.2 dB |
| MobileNetV2, regular | 35 | 4.9 | 38.2 dB | 43.8 dB |
| MobileNetV2, depthwise | 17 | 10.9 | 33.3 dB | 48.8 dB |

Depthwise layers lose the most under per-tensor, 15.5 dB or about 2.6 bits against about 1 bit for regular layers, so the expected effect is there but small

In no layer of either model is the largest channel more than 11 times the typical one

The worst layer is at 27.9 dB in MobileNetV2 and 27.7 dB in ResNet-18, so per-tensor leaves every layer of both models with about 4.5 bits of effective precision

Four of the five worst MobileNetV2 layers are the depthwise convolution of the first block of a stage, an observation from one checkpoint and not a rule

Likely explanation, not tested: weight decay on every layer kept channel ranges similar, and activations are quantized per-tensor in both static configurations, so their rounding error may hide the difference in the weights

The per-tensor result therefore holds for these checkpoints and is not evidence that per-tensor is safe for MobileNetV2 trained another way

## 2026-11-16 Entropy calibration produced the same model as min-max

Found while building the McNemar comparison: on 500 test images the entropy and min-max models agreed on every image, and `cmp` showed the two ONNX files were byte for byte identical

Run 1 shows the same pattern, each entropy configuration has exactly the accuracy of its min-max counterpart on both models and both targets

Cause: `quantize_static` builds the entropy histogram with 128 bins and reduces each candidate range to 128 quantized bins, so the search has one candidate, the full range, which is what min-max returns

`quantize_static` does not pass the histogram size on to the calibrator, checked in the source of ONNX Runtime 1.31 and 1.32, so the method name changed and nothing else did

None of the three validity checks could catch it, because each one checks a single configuration and none compares two configurations with each other

The acceptance check for FR5 only asked that both methods run, which they did, it now also requires the two methods to give different models

Fix: `quantize` runs the entropy calibrator itself through `create_calibrator`, saves the ranges with `save_tensors_data` and passes them to `quantize_static` through `calibration_cache_path`, which needs ONNX Runtime 1.31 or newer

The histogram has 4096 bins and each candidate is reduced to 256 levels, the 256 levels of an 8-bit quantizer across ONNX Runtime's two-sided histogram, with 16 histogram bins per level as in TensorRT's entropy calibrator

The setting was chosen for what it models, before its accuracy was known, choosing it by test accuracy would tune the method on the test set

A first attempt with 2048 bins and 128 levels models a 7-bit quantizer, a preview on the Mac with both settings gave entropy accuracies within 0.25 points of each other, so the result does not depend on this choice

That preview puts entropy 1.4 to 2.2 points below min-max on both models, Mac numbers that are not reported, run 2 provides the reported ones

`tests/test_calibration.py` fails on the old code: entropy and min-max must give different models on the cpu and gpu targets

Tests run entropy on a coarse histogram through `tests/conftest.py`, except the two that check the production setting, which keeps the suite at about 20 s instead of 105 s

Consequences: the entropy results of run 1 are invalid and FR5 is not met by run 1, so the whole matrix is rerun as run 2 in one session (C5), and run 1 stays in `results.db` as evidence of the bug

## 2026-12-02 Environment check script removed

`scripts/check_environment.py` was the week-1 feasibility check for INT8 on candidate machines, its findings are recorded in the GPU spike entries above

Its verdict still recommended the PyTorch quantization path dropped on 2026-10-22 and a CPU plus ARM fallback the plan rejects, and it did not check what the tool needs, TensorRT in ONNX Runtime

The tool checks its environment at run time instead: an unavailable target is skipped with its reason (FR6), validity check 3 records where every node ran, and the Colab notebook's environment cell checks the installed versions and the GPU

Its comment also dated INT8 tensor cores to compute capability 7.0, they arrived with 7.5 (Turing), the minimum NFR5 sets

## 2026-12-02 Dependency audit in CI and a minimum Pillow version

`pip-audit` runs in CI before lint and tests and fails the build on any known vulnerability in an installed package

Its first run found vulnerabilities in Pillow, filelock, pip and setuptools, all fixed by newer versions

Pillow is now a direct dependency with a minimum of 13.0, because the image folder loader opens images a user supplies, which makes the image decoder part of the attack surface like the model parsers in NFR2

The other three are not pinned, a fresh install picks up the fixed versions, and the audit fails the build if one does not

## 2026-12-02 No restriction on where model and dataset paths point

The plan listed rejecting paths outside an expected directory

`qia` runs on the user's own machine with the user's own permissions, and the paths come from the user's own command line, so restricting them would protect nothing the user does not already have access to

What protects the user is checking the content of the files: PyTorch files load with `weights_only=True`, and ONNX files are size-limited, checked and may not reference separate weight files (NFR2)

A restriction would be needed if `qia` ever accepted paths from someone else, for example as a web service

## 2026-12-03 Benchmark run 2 on Colab

Run 2 repeats the full matrix with the entropy calibration fix and per-image results, at commit 25ac15a on an NVIDIA L4 with an Intel Xeon at 2.20 GHz and 6 physical cores, ONNX Runtime 1.32.0 and TensorRT 10.16.1.11, PyTorch 2.14.1 and Python 3.13

All 66 measurements passed the three validity checks, and the 2 skips are dynamic quantization on the GPU, which has no TensorRT format

It took 74 minutes, against 44 for run 1, because entropy calibration now searches a 4096-bin histogram

A first attempt was lost when Colab shut the runtime down as idle: `qia run` ran in the background, which survives a lost browser connection but does not count as activity, so the notebook now keeps a cell running until the run ends and then saves the results to Drive by itself

Several benchmark processes were started by mistake in the next attempt, all were stopped and the database restored from Drive before the run that is reported started

Run 1's log and package list are now `results/run-1.log` and `results/pip-freeze-colab-run-1.txt`, run 2's are `results/run-2.log` and `results/pip-freeze-colab-run-2.txt`

Every reported number comes from run 2, run 1 stays in `results.db` as the evidence for the entropy calibration bug

## 2026-12-04 Findings of run 2

Static min-max quantization keeps accuracy: no static min-max configuration differs significantly from FP32 on either model or target after Holm correction over 34 comparisons (`results/significance.csv`)

The largest drop is MobileNetV2 per-tensor at 0.22 points, p 0.026 on the CPU and 0.035 on the GPU before correction and 0.45 and 0.56 after, so it is not reported as a difference

Dynamic quantization's 0.07-point gain on ResNet-18 is chance, 14 against 7 images, p 0.19, although it puts dynamic on the Pareto frontier of the accuracy chart

Entropy calibration costs 1.4 to 1.5 points on ResNet-18 and 2.1 to 2.3 points on MobileNetV2, on both targets, every comparison with its min-max counterpart and with FP32 at p below 0.0001 after correction, and the Mac preview with a 2048-bin histogram gave the same accuracies within 0.25 points

Likely explanation, not tested: entropy calibration clips the largest activations, which pays off when they are rare outliers, but in these models they seem to carry information the classifier needs

Entropy changes the ranges but not the format, so its speed and size match min-max

INT8 makes every model about 4 times smaller: ResNet-18 from 44.7 to 11.2 MB as an ONNX file and from 44.9 to 11.7 MB as a TensorRT engine, MobileNetV2 from 8.9 to 2.4 to 2.6 MB and from 9.4 to 3.2 MB

Speed gains depend on the model more than on the target: static INT8 makes ResNet-18 2.7 to 2.8 times faster at batch size 1 on the CPU and 3.1 to 3.2 times on the GPU, MobileNetV2 only 1.2 to 1.3 times on both

At batch size 64 ResNet-18 gains 3.5 to 3.6 times on the CPU and 3.9 to 4 times on the GPU, MobileNetV2 1.9 to 2.1 times and 3 times

Likely explanation, not tested: MobileNetV2 does little arithmetic per image, so at batch size 1 more of its time goes to work INT8 does not speed up, such as moving data and launching kernels, and a larger batch spreads that cost over more images

Dynamic quantization is the only configuration slower than FP32, 2.3 times on ResNet-18 and 13 times on MobileNetV2 at batch size 1 on the CPU, because it measures activation ranges and quantizes them again on every call

Static per-channel min-max is the configuration to recommend for both models and targets: as accurate as FP32 within chance and as fast as any static configuration

The plan expected per-tensor quantization to hurt MobileNetV2 badly, it did not, see the entry of 2026-11-16 on weight spread
