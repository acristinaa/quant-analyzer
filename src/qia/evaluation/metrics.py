"""Accuracy measurement for PyTorch models and ONNX Runtime sessions"""

from collections.abc import Callable

import onnxruntime as ort
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from qia.data.base import Sample
from qia.runtime import MAX_BATCH

Predictor = Callable[[torch.Tensor], torch.Tensor]
"""Maps a batch of images to the predicted class index of each image."""


def top1_accuracy(
    model: nn.Module,
    dataset: Dataset[Sample],
    *,
    device: torch.device,
    batch_size: int = 256,
) -> float:
    """Top-1 accuracy of a PyTorch model. Puts ``model`` into evaluation mode"""
    model.eval()

    def predict(images: torch.Tensor) -> torch.Tensor:
        logits: torch.Tensor = model(images.to(device))
        return logits.argmax(dim=1)

    with torch.no_grad():
        return _accuracy(predict, dataset, batch_size)


def onnx_top1_accuracy(
    session: ort.InferenceSession,
    dataset: Dataset[Sample],
    *,
    batch_size: int = MAX_BATCH,
) -> float:
    """Top-1 accuracy of an ONNX Runtime session.
    The default batch size is the largest the TensorRT engine accepts (docs/PROTOCOL.md)
    """
    input_name = session.get_inputs()[0].name

    def predict(images: torch.Tensor) -> torch.Tensor:
        logits = torch.from_numpy(session.run(None, {input_name: images.numpy()})[0])
        return logits.argmax(dim=1)

    return _accuracy(predict, dataset, batch_size)


def onnx_correct(
    session: ort.InferenceSession,
    dataset: Dataset[Sample],
    *,
    batch_size: int = MAX_BATCH,
) -> list[bool]:
    """whether each sample is classified correctly, in dataset order"""
    input_name = session.get_inputs()[0].name
    correct: list[bool] = []
    for images, labels in DataLoader(dataset, batch_size=batch_size):
        logits = torch.from_numpy(session.run(None, {input_name: images.numpy()})[0])
        correct.extend((logits.argmax(dim=1) == labels).tolist())
    return correct


def _accuracy(predict: Predictor, dataset: Dataset[Sample], batch_size: int) -> float:
    """Fraction of samples whose predicted class is the true label"""
    correct = 0
    total = 0
    for images, labels in DataLoader(dataset, batch_size=batch_size):
        correct += int((predict(images).cpu() == labels).sum())
        total += labels.numel()
    if total == 0:
        msg = "Cannot compute accuracy on an empty dataset"
        raise ValueError(msg)
    return correct / total
