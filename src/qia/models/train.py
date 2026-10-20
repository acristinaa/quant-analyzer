"""FP32 training for the built-in models, and checkpoint saving"""

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from qia.data.base import Sample

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainConfig:
    """Hyperparameters for one training run."""

    epochs: int = 30
    batch_size: int = 128
    max_lr: float = 0.1
    momentum: float = 0.9
    weight_decay: float = 5e-4
    seed: int = 0
    num_workers: int = 4


def select_device() -> torch.device:
    """The fastest available device: an NVIDIA GPU, then an Apple GPU, then the CPU"""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train(
    model: nn.Module,
    train_set: Dataset[Sample],
    config: TrainConfig,
    device: torch.device,
) -> list[float]:
    """Train ``model`` in place and return the mean training loss of each epoch

    SGD with Nesterov momentum and a one-cycle learning-rate schedule: the rate warms up to
    ``max_lr`` and then anneals towards zero, which reaches high accuracy in few epochs
    """
    torch.manual_seed(config.seed)
    loader = DataLoader(
        train_set,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        persistent_workers=config.num_workers > 0,
        generator=torch.Generator().manual_seed(config.seed),
    )
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=config.max_lr,
        momentum=config.momentum,
        nesterov=True,
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=config.max_lr, epochs=config.epochs, steps_per_epoch=len(loader)
    )
    loss_fn = nn.CrossEntropyLoss()
    model.to(device)

    epoch_losses: list[float] = []
    for epoch in range(config.epochs):
        model.train()
        running_loss = 0.0
        for images, labels in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(images.to(device)), labels.to(device))
            loss.backward()
            optimizer.step()
            scheduler.step()
            running_loss += loss.item()
        epoch_losses.append(running_loss / len(loader))
        logger.info("epoch %d/%d  loss %.4f", epoch + 1, config.epochs, epoch_losses[-1])
    return epoch_losses


def save_checkpoint(
    model: nn.Module,
    path: Path,
    *,
    model_name: str,
    metadata: dict[str, float | int | str],
) -> str:
    """Save the weights and run metadata, and return the file's SHA-256 digest.

    Weights are moved to the CPU first, so the file loads on a machine without the training
    device. Only tensors and plain values are stored, so it loads with ``weights_only=True``.
    """
    state_dict = {key: value.cpu() for key, value in model.state_dict().items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model_name, "state_dict": state_dict, "metadata": metadata}, path)
    return hashlib.sha256(path.read_bytes()).hexdigest()
