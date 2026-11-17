import logging
import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import numpy.typing as npt
import onnxruntime as ort
from torch.utils.data import DataLoader, Dataset

from qia.data.base import DatasetLoader, Sample
from qia.evaluation.latency import (
    LATENCY_ITERATIONS,
    THROUGHPUT_ITERATIONS,
    WARMUP_ITERATIONS,
    time_calls,
)
from qia.evaluation.metrics import onnx_correct, onnx_top1_accuracy
from qia.models.loader import ResolvedModel
from qia.quantize.configs import QuantConfig
from qia.quantize.onnx import quantize
from qia.runtime import (
    OPT_BATCH,
    PROVIDER,
    Target,
    create_session,
    node_placement,
    runs_entirely_on,
)
from qia.storage.store import Measurement, ResultStore, Skip

logger = logging.getLogger(__name__)

FP32 = "fp32"
EXPORT_TOLERANCE = 0.001  # validity check 1: fp32 onnx within 0.1 points of pytorch


@dataclass(frozen=True)
class Timing:
    """how many calls are discarded and timed (docs/PROTOCOL.md, timing procedure)"""

    warmup: int = WARMUP_ITERATIONS
    latency_iterations: int = LATENCY_ITERATIONS
    throughput_iterations: int = THROUGHPUT_ITERATIONS


@dataclass(frozen=True)
class BenchmarkSpec:
    """everything that defines a benchmark run apart from the data"""

    models: Sequence[ResolvedModel]
    configs: Sequence[QuantConfig]
    targets: Sequence[Target]
    repeats: int = 3
    seed: int = 0
    threads: int | None = None
    timing: Timing = field(default_factory=Timing)


@dataclass(frozen=True)
class _Cell:
    """one model, configuration and target, quantized and checked, ready to be measured"""

    model: str
    config: str
    target: Target
    path: Path
    engine_cache: Path | None
    invalid_reason: str | None


@dataclass(frozen=True)
class _TestInputs:
    """the test set for accuracy, and its first images as one batch for timing"""

    dataset: Dataset[Sample]
    batch: npt.NDArray[np.float32]


def run_benchmark(
    spec: BenchmarkSpec,
    data: DatasetLoader,
    workdir: Path,
    store: ResultStore,
    run_id: int,
) -> None:
    """prepare every cell, measure each once per repeat in shuffled order, and store the results"""
    cells = _prepare(spec, data, workdir, store, run_id)
    test_set = data.test_set()
    inputs = _TestInputs(test_set, _first_batch(test_set, OPT_BATCH))
    order = run_order(len(cells), spec.repeats, spec.seed)
    for done, (repeat, index) in enumerate(order, start=1):
        cell = cells[index]
        logger.info(
            "[%d/%d] %s %s %s, repeat %d",
            done,
            len(order),
            cell.model,
            cell.config,
            cell.target,
            repeat,
        )
        store.record(run_id, _measure(cell, repeat, spec, inputs))
    invalidated = store.invalidate_inconsistent_repeats(run_id)
    if invalidated:
        logger.warning("%d results invalidated: accuracy differed across repeats", invalidated)


def run_order(cell_count: int, repeats: int, seed: int) -> list[tuple[int, int]]:
    order: list[tuple[int, int]] = []
    for repeat in range(repeats):
        indices = list(range(cell_count))
        random.Random(seed + repeat).shuffle(indices)
        order.extend((repeat, index) for index in indices)
    return order


def _prepare(
    spec: BenchmarkSpec,
    data: DatasetLoader,
    workdir: Path,
    store: ResultStore,
    run_id: int,
) -> list[_Cell]:
    available = _available_providers()
    sample = _first_batch(data.test_set(), 1)
    cells: list[_Cell] = []
    for model in spec.models:
        export_problem = _check_export(model, data.test_set(), spec.threads)
        for target in spec.targets:
            for config in (None, *spec.configs):
                name = FP32 if config is None else config.name
                skip_reason = _skip_reason(config, target, available)
                if skip_reason is not None:
                    store.record_skip(run_id, Skip(model.name, name, target, skip_reason))
                    continue

                path, engine_cache = _build(model, config, target, data, workdir)
                placement = node_placement(path, target, sample, engine_cache=engine_cache)
                placement_problem = None
                if not runs_entirely_on(placement, target):
                    placement_problem = f"nodes ran outside {PROVIDER[target]}: {dict(placement)}"

                cells.append(
                    _Cell(
                        model.name,
                        name,
                        target,
                        path,
                        engine_cache,
                        export_problem or placement_problem,
                    )
                )
    return cells


def _build(
    model: ResolvedModel,
    config: QuantConfig | None,
    target: Target,
    data: DatasetLoader,
    workdir: Path,
) -> tuple[Path, Path | None]:
    """the model file for one configuration and target, and its engine cache on the gpu"""
    name = FP32 if config is None else config.name
    path = model.onnx_path
    if config is not None:
        path = workdir / f"{model.name}_{name}_{target}.onnx"
        quantize(model.onnx_path, path, config, target, data.calibration_set())

    engine_cache = None
    if target == "gpu":
        engine_cache = workdir / "engines" / f"{model.name}_{name}"
        engine_cache.mkdir(parents=True, exist_ok=True)
    return path, engine_cache


def _measure(cell: _Cell, repeat: int, spec: BenchmarkSpec, inputs: _TestInputs) -> Measurement:
    """one repeat of one cell: accuracy, batch-1 latency, full-batch throughput and size"""
    session = create_session(
        cell.path, cell.target, threads=spec.threads, engine_cache=cell.engine_cache
    )
    input_name = session.get_inputs()[0].name
    single = inputs.batch[:1]
    correct = onnx_correct(session, inputs.dataset)
    latency = time_calls(
        lambda: session.run(None, {input_name: single}),
        warmup=spec.timing.warmup,
        iterations=spec.timing.latency_iterations,
    )
    throughput = time_calls(
        lambda: session.run(None, {input_name: inputs.batch}),
        warmup=spec.timing.warmup,
        iterations=spec.timing.throughput_iterations,
    )
    return Measurement(
        model=cell.model,
        config=cell.config,
        target=cell.target,
        repeat_idx=repeat,
        accuracy=sum(correct) / len(correct),
        size_bytes=_size(cell),
        latency=latency,
        throughput=throughput,
        throughput_batch=len(inputs.batch),
        invalid_reason=cell.invalid_reason,
        correct=tuple(correct),
    )


def _check_export(
    model: ResolvedModel, test_set: Dataset[Sample], threads: int | None
) -> str | None:
    """validity check 1: fp32 onnx accuracy must match the pytorch reference within 0.1 points"""
    if model.reference_accuracy is None:
        return None
    session = create_session(model.onnx_path, "cpu", threads=threads)
    accuracy = onnx_top1_accuracy(session, test_set)
    if abs(accuracy - model.reference_accuracy) <= EXPORT_TOLERANCE:
        return None
    return f"FP32 ONNX accuracy {accuracy:.4f} differs from PyTorch {model.reference_accuracy:.4f}"


def _skip_reason(config: QuantConfig | None, target: Target, available: set[str]) -> str | None:
    """why a cell cannot be measured on this machine, or none if it can"""
    if PROVIDER[target] not in available:
        return f"{PROVIDER[target]} is not available on this machine"
    if config is not None and not config.supports(target):
        return f"{config.name} quantization does not run on the {target} target"
    return None


def _size(cell: _Cell) -> int:
    """cpu: the onnx file, gpu: the compiled tensorrt engine (docs/PROTOCOL.md, measurements)"""
    if cell.engine_cache is None:
        return cell.path.stat().st_size
    return sum(engine.stat().st_size for engine in cell.engine_cache.glob("*.engine"))


def _first_batch(dataset: Dataset[Sample], size: int) -> npt.NDArray[np.float32]:
    """the first ``size`` images of ``dataset``, or all of them if it is smaller"""
    images, _ = next(iter(DataLoader(dataset, batch_size=size)))
    batch: npt.NDArray[np.float32] = images.numpy()
    return batch


def _available_providers() -> set[str]:
    """execution providers this onnx runtime build includes"""
    return set(ort.get_available_providers())
