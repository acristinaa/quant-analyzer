# quant-analyzer

Quantization Impact Analyzer — measures how INT8 post-training quantization changes a model's accuracy, latency, throughput and size on the CPU and GPU of the same machine

## Setup

```bash
python -m venv .venv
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

## Running on Colab

The benchmark results come from Google Colab with an NVIDIA L4, which gives an x86 CPU and an INT8-capable GPU on the same machine

The notebook `notebooks/colab_runner.ipynb` contains no project code: it installs this package with its `gpu` option, runs `qia run` in the background and copies the results to Google Drive

1. Put `cifar-10-python.tar.gz` and the checkpoints in a Google Drive folder named `quant-analyzer`
2. While the repository is private, create a read-only GitHub token for it and store it as the Colab secret `GITHUB_TOKEN`, with notebook access switched on
3. Open the notebook in Colab, choose an L4 GPU runtime and run the cells in order
4. Copy `results.db` from Drive into `results/` before analysing

A full run of both models takes about 45 minutes and must stay in one session, so every number comes from the same machine

## Results

Results are stored in a SQLite database, `results/results.db` by default, together with every raw timing and the git commit, machine and library versions of each run

```bash
sqlite3 results/results.db "SELECT model, config, target, accuracy, latency_p50_ms FROM measurements WHERE status = 'ok'"
```

The database stays outside git; the run's log and exact package versions are in `results/`

## Documentation

- `docs/REQUIREMENTS.md`: requirements, constraints and where each came from
- `docs/PROTOCOL.md`: how every reported number is measured, including the validity checks
- `docs/DECISIONS.md`: dated record of decisions and findings

## Checks

The same checks run in CI on every pull request

```bash
ruff check .
ruff format --check .
mypy
pytest -q
```

## Layout

```
src/qia/
  cli.py           command line: qia train and qia run
  environment.py   commit, machine and library versions of a run
  runtime.py       ONNX Runtime sessions per target, placement check
  data/            CIFAR-10 and image-folder loaders, calibration and test splits
  models/          built-in architectures, training, safe model loading
  quantize/        ONNX export and INT8 quantization configurations
  evaluation/      accuracy, timing and the benchmark harness
  storage/         SQLite results store
tests/             unit tests and an end-to-end test of qia run
docs/              requirements, benchmarking protocol, decision log
notebooks/         Colab runner
results/           logs and package versions of the benchmark run
scripts/           environment check for benchmark machines
```

### Demo

`qia demo --model checkpoints/resnet18_seed0.pt` benchmarks FP32 against static per-channel INT8 on the CPU with the first 200 CIFAR-10 test images, one repeat, and writes the three charts and a small results database to `demo/`

It takes about a minute once CIFAR-10 is downloaded

The demo shows the tool working, its numbers vary from run to run and are not results of the study
