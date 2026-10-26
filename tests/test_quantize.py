"""Tests for ONNX export, per-target INT8 formats, and provider placement (FR4, validity checks)."""

from pathlib import Path

import numpy as np
import numpy.typing as npt
import onnx
import pytest
import torch
from onnx import numpy_helper
from torch import nn
from torch.utils.data import Dataset

from qia.data.base import Sample
from qia.quantize.configs import CONFIGS, QuantConfig
from qia.quantize.onnx import INPUT_NAME, export_onnx, quantize
from qia.runtime import Target, create_session, node_placement, runs_entirely_on

IMAGE_SHAPE = (3, 32, 32)
BATCH: npt.NDArray[np.float32] = np.random.default_rng(0).standard_normal(
    (4, *IMAGE_SHAPE), dtype=np.float32
)
CPU_CONFIGS = [c for c in CONFIGS.values() if c.supports("cpu")]
STATIC_CONFIGS = [c for c in CONFIGS.values() if c.static]


def _tiny_net() -> nn.Module:
    """Convolutions with batch norm, as in ResNet, small enough to quantize in about a second."""
    return nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1, bias=False),
        nn.BatchNorm2d(32),
        nn.ReLU(),
        nn.Conv2d(32, 64, 3, padding=1, bias=False),
        nn.BatchNorm2d(64),
        nn.ReLU(),
        nn.Conv2d(64, 128, 3, padding=1, bias=False),
        nn.BatchNorm2d(128),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(128, 10),
    )


class _RandomImages(Dataset[Sample]):
    """Twenty seeded random images: the calibration set size NFR4 allows in CI."""

    def __init__(self, count: int = 20) -> None:
        generator = torch.Generator().manual_seed(0)
        self._images = torch.randn(count, *IMAGE_SHAPE, generator=generator)

    def __len__(self) -> int:
        return len(self._images)

    def __getitem__(self, index: int) -> Sample:
        return self._images[index], 0


@pytest.fixture(scope="module")
def model() -> nn.Module:
    torch.manual_seed(0)
    return _tiny_net().eval()


@pytest.fixture(scope="module")
def fp32_path(model: nn.Module, tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("models") / "fp32.onnx"
    export_onnx(model, path, IMAGE_SHAPE)
    return path


def _quantize(fp32_path: Path, tmp_path: Path, config: QuantConfig, target: Target) -> Path:
    output = tmp_path / f"{config.name}_{target}.onnx"
    quantize(fp32_path, output, config, target, _RandomImages())
    return output


def _run_on_cpu(path: Path) -> npt.NDArray[np.float32]:
    logits: npt.NDArray[np.float32] = create_session(path, "cpu").run(None, {INPUT_NAME: BATCH})[0]
    return logits


def test_fp32_export_matches_pytorch(model: nn.Module, fp32_path: Path) -> None:
    with torch.no_grad():
        expected = model(torch.from_numpy(BATCH)).numpy()
    np.testing.assert_allclose(_run_on_cpu(fp32_path), expected, atol=1e-4)


@pytest.mark.parametrize("config", CPU_CONFIGS, ids=[c.name for c in CPU_CONFIGS])
def test_fr4_every_cpu_configuration_produces_a_runnable_model(
    config: QuantConfig, fp32_path: Path, tmp_path: Path
) -> None:
    logits = _run_on_cpu(_quantize(fp32_path, tmp_path, config, "cpu"))
    assert logits.shape == (4, 10)
    assert np.isfinite(logits).all()


@pytest.mark.parametrize("config", STATIC_CONFIGS, ids=[c.name for c in STATIC_CONFIGS])
def test_static_cpu_model_runs_every_convolution_as_an_integer_kernel(
    config: QuantConfig, fp32_path: Path, tmp_path: Path
) -> None:
    placement = node_placement(_quantize(fp32_path, tmp_path, config, "cpu"), "cpu", BATCH)

    assert runs_entirely_on(placement, "cpu")
    assert placement[("CPUExecutionProvider", "QLinearConv")] == 3
    assert placement[("CPUExecutionProvider", "Conv")] == 0


def test_static_quantization_shrinks_the_model_file(fp32_path: Path, tmp_path: Path) -> None:
    int8 = _quantize(fp32_path, tmp_path, CONFIGS["static_per_channel"], "cpu")
    assert int8.stat().st_size < 0.4 * fp32_path.stat().st_size


def test_gpu_format_is_symmetric_s8s8_with_float_biases(fp32_path: Path, tmp_path: Path) -> None:
    path = _quantize(fp32_path, tmp_path, CONFIGS["static_per_channel"], "gpu")
    graph = onnx.load(str(path)).graph
    initializers = {i.name: numpy_helper.to_array(i) for i in graph.initializer}
    zero_points = [initializers[n.input[2]] for n in graph.node if n.op_type == "QuantizeLinear"]
    dequantized_constants = [
        initializers[n.input[0]]
        for n in graph.node
        if n.op_type == "DequantizeLinear" and n.input[0] in initializers
    ]

    assert zero_points
    assert all(zp.dtype == np.int8 and not zp.any() for zp in zero_points)
    assert all(constant.dtype == np.int8 for constant in dequantized_constants)


def test_dynamic_quantization_is_rejected_for_the_gpu(fp32_path: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not supported on the gpu"):
        quantize(fp32_path, tmp_path / "out.onnx", CONFIGS["dynamic"], "gpu", _RandomImages())


def test_static_quantization_works_whatever_the_input_is_called(
    model: nn.Module, tmp_path: Path
) -> None:
    # External ONNX files name their input freely; ours is called "input"
    external = tmp_path / "external.onnx"
    torch.onnx.export(
        model,
        (torch.zeros(1, *IMAGE_SHAPE),),
        str(external),
        input_names=["images"],
        dynamic_axes={"images": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    int8 = tmp_path / "int8.onnx"

    quantize(external, int8, CONFIGS["static_per_channel"], "cpu", _RandomImages())

    logits = create_session(int8, "cpu").run(None, {"images": BATCH})[0]
    assert logits.shape == (4, 10)
