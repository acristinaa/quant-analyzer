from collections.abc import Sized
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from torch import Tensor
from torch.utils.data import Dataset, Subset

Sample = tuple[Tensor, int]  # an image tensor of shape (c, h, w) and its class index


class DatasetLoader(Protocol):
    """what the benchmark needs from a dataset: images to calibrate on and images to test on"""

    @property
    def num_classes(self) -> int: ...

    def calibration_set(self) -> Dataset[Sample]: ...

    def test_set(self) -> Dataset[Sample]: ...


@dataclass(frozen=True)
class FirstImages:
    """a dataset loader cut down to its first ``count`` calibration and test images"""

    data: DatasetLoader
    count: int

    @property
    def num_classes(self) -> int:
        return self.data.num_classes

    def calibration_set(self) -> Dataset[Sample]:
        return _first(self.data.calibration_set(), self.count)

    def test_set(self) -> Dataset[Sample]:
        return _first(self.data.test_set(), self.count)


def split_indices(n: int, first_size: int, seed: int) -> tuple[list[int], list[int]]:
    """seeded split of range(n) into two disjoint sorted lists, the first with first_size items"""
    if not 0 < first_size < n:
        msg = f"first_size must be between 1 and {n - 1}, got {first_size}"
        raise ValueError(msg)
    permutation = np.random.default_rng(seed).permutation(n)
    return sorted(permutation[:first_size].tolist()), sorted(permutation[first_size:].tolist())


def _first(dataset: Dataset[Sample], count: int) -> Dataset[Sample]:
    size = len(dataset) if isinstance(dataset, Sized) else count
    return Subset(dataset, range(min(count, size)))
