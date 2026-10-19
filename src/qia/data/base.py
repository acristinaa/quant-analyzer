"""The interface every dataset loader implements, and the seeded split they share"""

from typing import Protocol

import numpy as np
from torch import Tensor
from torch.utils.data import Dataset

Sample = tuple[Tensor, int]
"""One labelled example: an image tensor of shape (C, H, W) and its class index."""


class DatasetLoader(Protocol):
    """What the benchmark needs from a dataset: images to calibrate on and images to test on."""

    @property
    def num_classes(self) -> int: ...

    def calibration_set(self) -> Dataset[Sample]: ...

    def test_set(self) -> Dataset[Sample]: ...


def split_indices(n: int, first_size: int, seed: int) -> tuple[list[int], list[int]]:
    """Randomly partition ``range(n)`` into two disjoint, sorted index lists.

    The first list holds ``first_size`` indices and the second holds the rest, so together they
    cover every index exactly once. The same ``n``, ``first_size`` and ``seed`` always give the
    same partition.
    """
    if not 0 < first_size < n:
        msg = f"first_size must be between 1 and {n - 1}, got {first_size}"
        raise ValueError(msg)
    permutation = np.random.default_rng(seed).permutation(n)
    return sorted(permutation[:first_size].tolist()), sorted(permutation[first_size:].tolist())
