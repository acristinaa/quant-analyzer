"""Tests for the benchmark harness on the CPU, with the GPU unavailable (FR6, validity checks)"""

from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils.data import Dataset

from qia.data.base import Sample
from qia.evaluation import harness
from qia.evaluation.harness import BenchmarkSpec, Timing, run_benchmark, run_order
from qia.models.loader import ResolvedModel
from qia.quantize.configs import CONFIGS
from qia.quantize.onnx import export_onnx
from qia.storage.store import ResultStore, RunInfo

IMAGE_SHAPE = (3, 32, 32)
RUN = RunInfo(
    git_commit="abc1234",
    seed=0,
    cpu_model="Test CPU",
    physical_cores=2,
    gpu_model=None,
    torch_version="2.13.0",
    onnxruntime_version="1.31.0",
    tensorrt_version=None,
)


class _RandomImages(Dataset[Sample]):
    """Twenty seeded random images: the dataset size NFR4 allows in CI"""

    def __init__(self, count: int = 20) -> None:
        generator = torch.Generator().manual_seed(0)
        self._images = torch.randn(count, *IMAGE_SHAPE, generator=generator)

    def __len__(self) -> int:
        return len(self._images)

    def __getitem__(self, index: int) -> Sample:
        return self._images[index], index % 10


class _TinyData:
    @property
    def num_classes(self) -> int:
        return 10

    def calibration_set(self) -> Dataset[Sample]:
        return _RandomImages()

    def test_set(self) -> Dataset[Sample]:
        return _RandomImages()


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory: pytest.TempPathFactory) -> ResolvedModel:
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1, bias=False),
        nn.BatchNorm2d(16),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(16, 10),
    ).eval()
    path = tmp_path_factory.mktemp("models") / "tiny_fp32.onnx"
    export_onnx(model, path, IMAGE_SHAPE)
    return ResolvedModel("tiny", path)


@pytest.fixture(autouse=True)
def gpu_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    # Fixed explicitly, so these tests mean the same on a machine that does have TensorRT.
    monkeypatch.setattr(harness, "_available_providers", lambda: {"CPUExecutionProvider"})


def _spec(model: ResolvedModel) -> BenchmarkSpec:
    return BenchmarkSpec(
        models=[model],
        configs=list(CONFIGS.values()),
        targets=["cpu", "gpu"],
        repeats=2,
        timing=Timing(warmup=1, latency_iterations=3, throughput_iterations=2),
    )


def test_every_cpu_cell_is_measured_each_repeat_and_the_missing_gpu_is_skipped(
    tiny_model: ResolvedModel, tmp_path: Path
) -> None:
    with ResultStore(tmp_path / "results.db") as store:
        run_id = store.start_run(RUN)
        run_benchmark(_spec(tiny_model), _TinyData(), tmp_path / "work", store, run_id)
        measurements = store.measurements(run_id)
        skips = store.skips(run_id)

    # fp32 plus every quantization configuration, each measured in both repeats
    assert len(measurements) == (1 + len(CONFIGS)) * 2
    assert {m.config for m in measurements} == {"fp32", *CONFIGS}
    assert all(m.target == "cpu" and m.invalid_reason is None for m in measurements)
    assert all(len(m.latency.raw_ms) == 3 for m in measurements)
    assert all(m.correct is not None and len(m.correct) == 20 for m in measurements)
    assert len(skips) == 1 + len(CONFIGS)
    assert all(s.target == "gpu" and "not available" in s.reason for s in skips)


def test_a_failed_export_check_invalidates_every_result_of_that_model(
    tiny_model: ResolvedModel, tmp_path: Path
) -> None:
    impossible = replace(tiny_model, reference_accuracy=2.0)
    spec = replace(
        _spec(impossible), configs=[CONFIGS["static_per_channel"]], targets=["cpu"], repeats=1
    )
    with ResultStore(tmp_path / "results.db") as store:
        run_id = store.start_run(RUN)
        run_benchmark(spec, _TinyData(), tmp_path / "work", store, run_id)
        measurements = store.measurements(run_id)

    assert len(measurements) == 2
    assert all(
        m.invalid_reason is not None and m.invalid_reason.startswith("FP32 ONNX accuracy")
        for m in measurements
    )


def test_run_order_covers_every_cell_once_per_repeat_and_is_reproducible() -> None:
    order = run_order(cell_count=20, repeats=3, seed=0)
    per_repeat = [[index for repeat, index in order if repeat == r] for r in range(3)]

    assert all(sorted(indices) == list(range(20)) for indices in per_repeat)
    assert per_repeat[0] != per_repeat[1]
    assert run_order(cell_count=20, repeats=3, seed=0) == order
