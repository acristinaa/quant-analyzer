"""Tests for the dataset loaders and the calibration/test split (FR2, FR3)."""

from pathlib import Path

import pytest
from PIL import Image
from torch.utils.data import Subset

from qia.data.base import DatasetLoader, split_indices
from qia.data.imagefolder import ImageFolderLoader


def test_fr3_split_is_disjoint_and_covers_every_index() -> None:
    first, second = split_indices(100, 10, seed=0)
    assert len(first) == 10
    assert set(first).isdisjoint(second)
    assert sorted(first + second) == list(range(100))


def test_fr3_split_is_identical_for_the_same_seed() -> None:
    assert split_indices(100, 10, seed=0) == split_indices(100, 10, seed=0)


def test_split_changes_with_the_seed() -> None:
    assert split_indices(100, 10, seed=0) != split_indices(100, 10, seed=1)


@pytest.mark.parametrize("first_size", [0, 100])
def test_split_rejects_a_size_that_leaves_one_side_empty(first_size: int) -> None:
    with pytest.raises(ValueError, match="first_size"):
        split_indices(100, first_size, seed=0)


def _make_image_folder(root: Path, classes: int, per_class: int) -> Path:
    for c in range(classes):
        class_dir = root / f"class_{c}"
        class_dir.mkdir(parents=True)
        for i in range(per_class):
            Image.new("RGB", (40, 30), color=(c * 50, i * 20, 0)).save(class_dir / f"{i}.png")
    return root


def test_fr2_imagefolder_loads_a_directory_it_has_never_seen(tmp_path: Path) -> None:
    root = _make_image_folder(tmp_path, classes=3, per_class=5)
    loader: DatasetLoader = ImageFolderLoader(root, image_size=16, calibration_fraction=0.2)

    calibration = loader.calibration_set()
    test = loader.test_set()
    image, label = test[0]

    assert loader.num_classes == 3
    assert isinstance(calibration, Subset)
    assert isinstance(test, Subset)
    assert set(calibration.indices).isdisjoint(test.indices)
    assert len(calibration) + len(test) == 15
    assert tuple(image.shape) == (3, 16, 16)
    assert 0 <= label < 3


def test_imagefolder_rejects_a_missing_directory(tmp_path: Path) -> None:
    with pytest.raises(NotADirectoryError):
        ImageFolderLoader(tmp_path / "does_not_exist")
