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

## 2026-10-20 — Harness deferred from PR 5 to PR 10

**Decision.** PR 5 contains only the timing procedure (`latency.py`); the benchmark harness
moves to PR 10, alongside the results store and `qia run`

**Why.** The harness orchestrates quantization configurations, targets, and storage, none of
which existed yet. Written first, it would have encoded guesses about their interfaces and
been rewritten once they existed