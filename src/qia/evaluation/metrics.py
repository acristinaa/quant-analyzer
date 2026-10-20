"""Accuracy measurement"""

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from qia.data.base import Sample


def top1_accuracy(
    model: nn.Module,
    dataset: Dataset[Sample],
    *,
    device: torch.device,
    batch_size: int = 256,
) -> float:
    """Fraction of samples whose highest-scoring class is the true label.

    Correct predictions are counted batch by batch, so memory use does not grow with the size of
    the dataset. Puts ``model`` into evaluation mode.
    """
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in DataLoader(dataset, batch_size=batch_size):
            predictions = model(images.to(device)).argmax(dim=1)
            correct += int((predictions == labels.to(device)).sum())
            total += labels.numel()
    if total == 0:
        msg = "Cannot compute accuracy on an empty dataset"
        raise ValueError(msg)
    return correct / total
