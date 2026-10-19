"""A user-supplied labelled image directory: one subfolder per class."""

from pathlib import Path

import torch
from torch.utils.data import Dataset, Subset
from torchvision import datasets
from torchvision.transforms import v2

from qia.data.base import Sample, split_indices

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
_RESIZE_RATIO = 256 / 224  # ImageNet convention: resize the short side, then centre-crop


class ImageFolderLoader:
    """Loads ``root/<class_name>/<image>`` and splits it into calibration and test sets.

    Images are resized and centre-cropped to ``image_size`` and normalised with ImageNet
    statistics, the preprocessing most pretrained image models expect. A seeded fraction of the
    images is held out for calibration; the rest form the test set.
    """

    def __init__(
        self,
        root: Path,
        *,
        image_size: int = 224,
        calibration_fraction: float = 0.1,
        seed: int = 0,
    ) -> None:
        root = root.expanduser().resolve()
        if not root.is_dir():
            msg = f"Dataset directory not found: {root}"
            raise NotADirectoryError(msg)

        transform = v2.Compose(
            [
                v2.Resize(round(image_size * _RESIZE_RATIO)),
                v2.CenterCrop(image_size),
                v2.ToImage(),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
        dataset = datasets.ImageFolder(root, transform=transform)
        calibration_size = max(1, round(len(dataset) * calibration_fraction))

        self._dataset = dataset
        self._num_classes = len(dataset.classes)
        self._calibration_idx, self._test_idx = split_indices(len(dataset), calibration_size, seed)

    @property
    def num_classes(self) -> int:
        return self._num_classes

    def calibration_set(self) -> Dataset[Sample]:
        return Subset(self._dataset, self._calibration_idx)

    def test_set(self) -> Dataset[Sample]:
        return Subset(self._dataset, self._test_idx)
