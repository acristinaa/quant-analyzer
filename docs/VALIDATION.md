# Validation

How to check that `qia` works and that its results can be trusted, and what has been checked so far

## Quick check

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,cpu]"
pytest -q
qia demo --model checkpoints/resnet18_seed0.pt
```

The tests take about 25 s and the demo about a minute once CIFAR-10 is downloaded, and the demo writes three charts and a small results database to `demo/`

## Automated checks

CI runs on every push to `main` and every pull request: `pip-audit`, `ruff check`, `ruff format --check`, `mypy` in strict mode and the 81 tests

The tests run on the CPU with tiny models and 20 images, the GPU is fixed as unavailable so they mean the same on any machine

| Requirement | What proves it |
|---|---|
| FR1 model as a checkpoint, bare weights or ONNX | `test_fr1_checkpoint_from_qia_train_resolves_to_a_runnable_onnx`, `test_fr1_bare_weights_resolve_when_the_architecture_is_named` and `test_fr1_onnx_from_any_source_is_used_as_is` in `tests/test_loader.py` |
| FR2 a user's own image folder | `test_fr2_imagefolder_loads_a_directory_it_has_never_seen` in `tests/test_data.py` |
| FR3 disjoint, seeded calibration and test sets | `test_fr3_split_is_disjoint_and_covers_every_index` and `test_fr3_split_is_identical_for_the_same_seed` in `tests/test_data.py` |
| FR4 every quantization configuration | `test_fr4_every_cpu_configuration_produces_a_runnable_model` in `tests/test_quantize.py` |
| FR5 entropy and min-max calibration | `test_fr5_entropy_calibration_gives_a_different_model_than_min_max` in `tests/test_calibration.py`, on both targets |
| FR6 a missing target is skipped with its reason | `test_fr6_skipped_targets_are_recorded_with_their_reason` in `tests/test_store.py` and `test_every_cpu_cell_is_measured_each_repeat_and_the_missing_gpu_is_skipped` in `tests/test_harness.py` |
| FR8 every number traceable to its run | `test_fr8_measurements_round_trip_with_raw_timings_after_reopening` and `test_fr8_each_number_is_traceable_to_its_commit_with_plain_sql` in `tests/test_store.py` |
| FR9 charts from stored results alone | `test_fr9_all_three_charts_are_built_from_summaries_alone` in `tests/test_plots.py` |
| FR10 the demo | `test_fr10_qia_demo_compares_fp32_and_int8_and_draws_the_charts` in `tests/test_cli.py` |
| NFR2 untrusted model files | `test_nfr2_a_file_that_runs_code_when_loaded_is_rejected_without_running`, `test_oversized_onnx_is_rejected_before_parsing` and `test_onnx_referencing_separate_weight_files_is_rejected` in `tests/test_loader.py` |
| NFR3 a model is one registry entry | `test_every_registered_model_maps_a_cifar_batch_to_class_scores` in `tests/test_models.py` |
| NFR4 the pipeline end to end in CI | `test_nfr4_qia_run_benchmarks_an_external_model_on_a_user_dataset_end_to_end` in `tests/test_cli.py`, with `qia compare` and `qia demo` tested the same way |

Statistics are checked against values worked out by hand: timing percentiles in `tests/test_latency.py` with a scripted clock, and McNemar's test and the Holm correction in `tests/test_significance.py`

## Checks inside every benchmark run

Three validity checks run during every `qia run` and mark a measurement invalid instead of dropping it (docs/PROTOCOL.md)

1. The FP32 ONNX model's accuracy matches the PyTorch model's within 0.1 points
2. Accuracy is identical across the three repeats, since inference on fixed inputs is deterministic
3. ONNX Runtime's profiler shows every node ran on the intended target, since ONNX Runtime moves nodes a provider rejects to the CPU without an error

Run 2 passed all three for all 66 measurements

`qia compare` then tests every accuracy difference with McNemar's exact test on per-image results, corrected for 34 comparisons, so no difference is reported that chance explains

## Reproducing the reported results

1. Check the checkpoints against the SHA-256 hashes recorded in `docs/DECISIONS.md`
2. Run the notebook as the README's Colab section describes, on an L4 runtime
3. Copy `results.db` into `results/` and run `qia report` and `qia compare`

Timings differ between Colab machines, as runs 1 and 2 show, so a rerun reproduces the accuracy results exactly and the timing results within that spread, every number in the findings comes from run 2

## What validation found

- Entropy calibration produced the same model as min-max, found by comparing per-image results and confirmed byte for byte, fixed with a regression test and the whole benchmark rerun (docs/DECISIONS.md, 2026-11-16)
- `--limit` invalidated every result, because the export check compared accuracy on fewer images with the reference on the full test set
- On a clean clone on macOS the README's first setup command failed, because macOS has no `python` command, it now names Python 3.12
- `pip-audit` found known vulnerabilities in Pillow, which decodes the images users supply, it is now required at 13.0 or newer
- The chart's fixed accuracy axis hid entropy results more than 1.5 points below FP32, a test now checks that every point is visible

## Limits

- One dataset, CIFAR-10, and two architectures
- One machine type, a Colab L4 with a virtualized CPU shared with other users, so CPU timings vary more than on dedicated hardware
- `qia demo` and runs on a Mac show the tool working, but their numbers are not results of the study (NFR5)
