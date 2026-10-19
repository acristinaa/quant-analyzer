"""CIFAR-10 with the three disjoint splits defined in docs/PROTOCOL.md."""

from pathlib import Path

import torch
from torch.utils.data import Dataset, Subset
from torchvision import datasets
from torchvision.transforms import v2

from qia.data.base import Sample, split_indices

NUM_CLASSES = 10
CALIBRATION_SIZE = 1_000
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)

_EVAL_TRANSFORM = v2.Compose(
    [v2.ToImage(), v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD)]
)
_TRAIN_TRANSFORM = v2.Compose(
    [v2.RandomCrop(32, padding=4), v2.RandomHorizontalFlip(), _EVAL_TRANSFORM]
)


class Cifar10Loader:
    """CIFAR-10 split into train, calibration, and test sets.

    Calibration images are a seeded sample of the official train set and are excluded from
    training. The official test set is used only for evaluation, never for calibration.
    """

    def __init__(
        self,
        root: Path,
        *,
        seed: int = 0,
        calibration_size: int = CALIBRATION_SIZE,
        download: bool = True,
    ) -> None:
        # The train images are loaded twice because the transform belongs to the dataset object:
        # training needs augmentation, calibration must see the images exactly as at test time.
        train_plain = datasets.CIFAR10(
            root, train=True, transform=_EVAL_TRANSFORM, download=download
        )
        self._train_augmented = datasets.CIFAR10(
            root, train=True, transform=_TRAIN_TRANSFORM, download=download
        )
        self._train_plain = train_plain
        self._test: Dataset[Sample] = datasets.CIFAR10(
            root, train=False, transform=_EVAL_TRANSFORM, download=download
        )
        self._calibration_idx, self._train_idx = split_indices(
            len(train_plain), calibration_size, seed
        )

    @property
    def num_classes(self) -> int:
        return NUM_CLASSES

    def train_set(self) -> Dataset[Sample]:
        """Augmented train images, minus the calibration images. Used only for fine-tuning."""
        return Subset(self._train_augmented, self._train_idx)

    def calibration_set(self) -> Dataset[Sample]:
        return Subset(self._train_plain, self._calibration_idx)

    def test_set(self) -> Dataset[Sample]:
        return self._test
