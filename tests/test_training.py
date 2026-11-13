"""Tests for accuracy measurement, training, and checkpoints"""

from pathlib import Path

import torch
from torch import nn
from torch.utils.data import Dataset

from qia.data.base import Sample
from qia.evaluation.metrics import onnx_top1_accuracy, top1_accuracy
from qia.models.train import TrainConfig, save_checkpoint, train
from qia.quantize.onnx import export_onnx
from qia.runtime import create_session

CPU = torch.device("cpu")


class _ListDataset(Dataset[Sample]):
    def __init__(self, samples: list[Sample]) -> None:
        self._samples = samples

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int) -> Sample:
        return self._samples[index]


class _AlwaysClassZero(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tensor([[1.0, 0.0]]).repeat(x.shape[0], 1)


def test_top1_accuracy_counts_correct_predictions_across_batches() -> None:
    samples = [(torch.zeros(3), label) for label in [0, 1, 0, 1, 0]]
    accuracy = top1_accuracy(_AlwaysClassZero(), _ListDataset(samples), device=CPU, batch_size=2)
    assert accuracy == 3 / 5


def test_training_reduces_loss_on_a_learnable_problem() -> None:
    # Two linearly separable classes: the label is the sign of the first feature.
    features = torch.randn(64, 4, generator=torch.Generator().manual_seed(0))
    samples = [(x, int(x[0] > 0)) for x in features]
    config = TrainConfig(epochs=5, batch_size=16, num_workers=0)

    losses = train(nn.Linear(4, 2), _ListDataset(samples), config, CPU)

    assert losses[-1] < losses[0]


def test_checkpoint_loads_with_safe_deserialization(tmp_path: Path) -> None:
    model = nn.Linear(4, 2)
    path = tmp_path / "model.pt"

    digest = save_checkpoint(model, path, model_name="linear", metadata={"seed": 0})
    loaded = torch.load(path, weights_only=True)

    assert len(digest) == 64
    assert loaded["model"] == "linear"
    assert torch.equal(loaded["state_dict"]["weight"], model.weight)


def test_onnx_accuracy_matches_pytorch_accuracy_on_the_same_model(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = nn.Sequential(nn.Flatten(), nn.Linear(3 * 4 * 4, 3)).eval()
    generator = torch.Generator().manual_seed(0)
    images = torch.randn(50, 3, 4, 4, generator=generator)
    labels = torch.randint(0, 3, (50,), generator=generator)
    dataset = _ListDataset([(x, int(y)) for x, y in zip(images, labels, strict=True)])
    path = tmp_path / "model.onnx"
    export_onnx(model, path, (3, 4, 4))

    expected = top1_accuracy(model, dataset, device=CPU)

    assert onnx_top1_accuracy(create_session(path, "cpu"), dataset, batch_size=16) == expected
