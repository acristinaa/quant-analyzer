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
