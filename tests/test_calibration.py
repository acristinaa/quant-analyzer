from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils.data import Dataset

from qia.data.base import Sample
from qia.quantize.configs import CONFIGS
from qia.quantize.onnx import export_onnx, quantize
from qia.runtime import Target

IMAGE_SHAPE = (3, 32, 32)


class _RandomImages(Dataset[Sample]):
    def __init__(self, count: int = 20) -> None:
        generator = torch.Generator().manual_seed(0)
        self._images = torch.randn(count, *IMAGE_SHAPE, generator=generator)

    def __len__(self) -> int:
        return len(self._images)

    def __getitem__(self, index: int) -> Sample:
        return self._images[index], index % 10


@pytest.fixture(scope="module")
def fp32(tmp_path_factory: pytest.TempPathFactory) -> Path:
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
    return path


@pytest.mark.production_entropy_bins
@pytest.mark.parametrize("target", ["cpu", "gpu"])
def test_fr5_entropy_calibration_gives_a_different_model_than_min_max(
    fp32: Path, tmp_path: Path, target: Target
) -> None:
    minmax = tmp_path / "minmax.onnx"
    entropy = tmp_path / "entropy.onnx"

    quantize(fp32, minmax, CONFIGS["static_per_tensor"], target, _RandomImages())
    quantize(fp32, entropy, CONFIGS["static_per_tensor_entropy"], target, _RandomImages())

    assert minmax.read_bytes() != entropy.read_bytes()
