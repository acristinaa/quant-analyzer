# Architecture

One command line, `qia`, drives a pipeline that turns a model and a dataset into stored measurements, and analysis commands that turn stored measurements into tables and charts

```mermaid
flowchart LR
    model[model file] --> loader[models/loader.py<br/>validate, export to ONNX]
    dataset[dataset] --> data[data/<br/>calibration and test sets]
    loader --> quantize[quantize/<br/>INT8 per configuration and target]
    data --> quantize
    quantize --> harness[evaluation/harness.py<br/>validity checks, accuracy, timing]
    data --> harness
    harness --> store[(storage/<br/>results.db)]
    store --> analysis[analysis/<br/>summaries, charts, significance]
    analysis --> outputs[results/ and figures/]
```

## Modules

| Module | Responsibility |
|---|---|
| `cli.py` | Parses the six commands and wires the parts together, the only module that knows all of them |
| `data/` | The `DatasetLoader` protocol, with CIFAR-10 and image-folder loaders and `FirstImages`, which cuts any loader down for `--limit` and the demo |
| `models/` | The registry of built-in architectures, training, and `loader.py`, which turns any accepted model file into ONNX |
| `quantize/` | The registry of quantization configurations, ONNX export, and INT8 quantization in each target's format |
| `runtime.py` | ONNX Runtime sessions configured per target, and where each node actually ran |
| `evaluation/` | `latency.py` knows how to time a call, `metrics.py` how to measure accuracy, `harness.py` what to measure and in which order |
| `storage/` | `ResultStore`, the only code that reads or writes the database |
| `analysis/` | Summaries, charts, McNemar comparisons and weight spread, all computed from stored results |
| `environment.py` | The commit, machine and library versions recorded with each run |

## Design decisions

### One runtime for both targets

Both targets run the same ONNX file through ONNX Runtime, the CPU with its own kernels and the GPU through TensorRT, so a difference between targets comes from the hardware and the INT8 format, not from two different frameworks

The PyTorch quantization path was dropped for this reason, see `DECISIONS.md` (2026-10-22)

### Everything after the loader is ONNX

`models/loader.py` is the only module that knows a model can arrive as a checkpoint, as bare weights or as ONNX, and everything downstream receives an ONNX file

This also puts every check on untrusted model files in one place: PyTorch files load with `weights_only=True`, ONNX files are size-limited, validated and may not reference separate weight files (NFR2)

### Registries for models and configurations

A built-in model is one function in `models/registry.py` and a quantization configuration is one entry in `quantize/configs.py`, and the harness, the store and the charts read them without naming any of them

MobileNetV2 was added as a single registry entry (NFR3), and `qia compare` derives which configurations to compare from their settings, so a new configuration is compared without changing analysis code

### A loader protocol, not dataset classes

The harness only asks a dataset for its number of classes, its calibration set and its test set, so CIFAR-10, a user's image folder, `--limit` and the demo all go through the same code

### Immutable specifications and records

`BenchmarkSpec`, `QuantConfig`, `Measurement` and `Summary` are frozen dataclasses: a run is fully described before it starts and a measurement cannot change after it is recorded

### Measurement separated from orchestration

`time_calls` takes the call to time and the clock to time it with, so the timing statistics are tested with a scripted clock in milliseconds, without a model

The harness decides what to measure and shuffles the order in every repeat, so slow drift on the machine spreads across configurations instead of favouring one (docs/PROTOCOL.md)

### Target formats in one place

What makes the two targets different lives in two functions: `_format_options` in `quantize/onnx.py` chooses U8S8 for the CPU and S8S8 with FP32 biases for TensorRT, and `create_session` in `runtime.py` keeps graph optimizations on the CPU and switches them off for TensorRT

### SQLite as the record, CSV as the view

Every measurement is written in its own transaction with its raw timings and per-image results, so an interrupted run keeps everything it measured, and foreign keys and unique constraints reject a measurement without a run or one stored twice

The committed CSV files are views computed from the database, which stays outside git

### Analysis reads only the database

`qia report` and `qia compare` need neither a model nor a dataset, so a run measured on Colab is analysed on any machine, and the charts are built from stored results alone (FR9)

## Extending

- A built-in model: one function in `models/registry.py`
- A quantization configuration: one entry in `quantize/configs.py`, which then appears in `qia run`, the charts and `qia compare`
- A dataset format: a class with `num_classes`, `calibration_set()` and `test_set()`
- A hardware target is the one extension that is not a single entry: it needs a provider and session options in `runtime.py`, a format in `quantize/onnx.py`, the `Target` type and the database's check on target names, which matches C1 keeping other devices out of scope
