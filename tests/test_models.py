"""Tests for the built-in model registry (NFR3)."""

import pytest
import torch

from qia.models.registry import available, build


@pytest.mark.parametrize("name", available())
def test_every_registered_model_maps_a_cifar_batch_to_class_scores(name: str) -> None:
    model = build(name, num_classes=10).eval()
    with torch.no_grad():
        logits = model(torch.randn(2, 3, 32, 32))
    assert logits.shape == (2, 10)


def test_build_rejects_an_unknown_name() -> None:
    with pytest.raises(ValueError, match="Unknown model"):
        build("does_not_exist", num_classes=10)
