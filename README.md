# quant-analyzer

Quantization Impact Analyzer — measures how INT8 post-training quantization changes a model's accuracy, latency, throughput and size on the CPU and GPU of the same machine

## Setup

Requires Python 3.12, the version CI tests with

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,cpu]"
```

Install exactly one of the `cpu` and `gpu` options: both install the same `onnxruntime` module, and with both present one silently replaces the other

| Option | Use on | Brings |
|---|---|---|
| `cpu` | Development machines and CI | ONNX Runtime for the CPU |
| `gpu` | Linux with an NVIDIA GPU of compute capability 7.5 or higher | ONNX Runtime with TensorRT 10 |

## Usage

Train a built-in model on CIFAR-10 (the dataset downloads into `data/` on first use)

```bash
qia train --model resnet18 --out checkpoints/resnet18_seed0.pt
```

Benchmark one or more models across every quantization configuration, on the CPU and the GPU, with three repeats

```bash
qia run --model checkpoints/resnet18_seed0.pt --model checkpoints/mobilenet_v2_seed0.pt
```

Benchmark a model from another source on your own labelled images, one subfolder per class

```bash
qia run --model their_model.onnx --dataset path/to/images/ --targets cpu
```

A quick check on 500 images with one repeat

```bash
qia run --model checkpoints/resnet18_seed0.pt --limit 500 --repeats 1
```

PyTorch files are only accepted as weights for a built-in architecture, because loading an arbitrary PyTorch file can execute code it contains; models from other sources are accepted as ONNX

Run `qia run --help` for every option


### Demo

The trained checkpoints are attached to the [v1.0 release](https://github.com/acristinaa/quant-analyzer/releases/tag/v1.0): put them in `checkpoints/` and compare `shasum -a 256 checkpoints/*.pt` with the hashes in `docs/DECISIONS.md`

```bash
qia demo --model checkpoints/resnet18_seed0.pt
```

Benchmarks FP32 against static per-channel INT8 on the CPU with the first 200 CIFAR-10 test images, one repeat, and writes the three charts and a small results database to `demo/`

It takes about a minute once CIFAR-10 is downloaded

The demo shows the tool working, its numbers vary from run to run and are not results of the study

## Analysis

Summarize a run into `results/summary.csv` and the charts in `figures/`

```bash
qia report
```

Test whether the accuracy differences between configurations are real, with McNemar's test on per-image results and a Holm correction, written to `results/significance.csv`

```bash
qia compare
```

Compare per-tensor and per-channel weight quantization layer by layer for a built-in model, written to `results/weights_<model>.csv`

```bash
qia weights --model checkpoints/mobilenet_v2_seed0.pt
```

`qia report` and `qia compare` use the latest run in `results/results.db` unless `--run` names another

## Running on Colab

The benchmark results come from Google Colab with an NVIDIA L4, which gives an x86 CPU and an INT8-capable GPU on the same machine

The notebook `notebooks/colab_runner.ipynb` contains no project code: it installs this package with its `gpu` option, runs `qia run` in the background and copies the results to Google Drive

1. Put `cifar-10-python.tar.gz` and the checkpoints in a Google Drive folder named `quant-analyzer`
2. While the repository is private, create a read-only GitHub token for it and store it as the Colab secret `GITHUB_TOKEN`, with notebook access switched on
3. Open the notebook in Colab, choose an L4 GPU runtime and run the cells in order
4. Copy `results.db` from Drive into `results/` before analysing, and the run's `run.log` and `pip-freeze-colab.txt` as `results/run-N.log` and `results/pip-freeze-colab-run-N.txt`, where N is the run id

A full run of both models takes about 75 minutes and must stay in one session, so every number comes from the same machine

## Results

Results are stored in a SQLite database, `results/results.db` by default, together with every raw timing, whether each test image was classified correctly, and the git commit, machine and library versions of each run

```bash
sqlite3 results/results.db "SELECT model, config, target, accuracy, latency_p50_ms FROM measurements WHERE status = 'ok'"
```

The database stays outside git; the summary and analysis tables, the run's log and its exact package versions are in `results/`

## Documentation

- `docs/REQUIREMENTS.md`: requirements, constraints and where each came from
- `docs/PROTOCOL.md`: how every reported number is measured, including the validity checks
- `docs/ARCHITECTURE.md`: how the modules fit together and why they are built that way
- `docs/VALIDATION.md`: how to check the tool, which test proves each requirement, and what validation found
- `docs/DECISIONS.md`: dated record of decisions and findings

## Checks

The same checks run in CI on every pull request, together with `pip-audit`, which fails the build on any installed package with a known vulnerability

```bash
ruff check .
ruff format --check .
mypy
pytest -q
```

## Layout

```
src/qia/
  cli.py           command line: train, run, report, compare, weights and demo
  environment.py   commit, machine and library versions of a run
  runtime.py       ONNX Runtime sessions per target, placement check
  data/            CIFAR-10 and image-folder loaders, calibration and test splits
  models/          built-in architectures, training, safe model loading
  quantize/        ONNX export, INT8 quantization and calibration
  evaluation/      accuracy, timing and the benchmark harness
  storage/         SQLite results store
  analysis/        summaries, charts, significance tests and weight spread
tests/             unit tests and end-to-end tests of qia run, compare and demo
docs/              requirements, benchmarking protocol, decision log
notebooks/         Colab runner
results/           summary and analysis tables, logs and package versions of the benchmark run
figures/           charts of the benchmark run
```
