# quant-analyzer

Quantization Impact Analyzer — measures the accuracy, model-size, and latency
impact of post-training quantization across CPU and GPU targets.

## Development setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Checks

The same checks run in CI on every push:

```bash
ruff check .
ruff format --check .
mypy
pytest -q
```

## Layout

```
src/qia/     package code
tests/       test suite
```
