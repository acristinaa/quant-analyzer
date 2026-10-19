"""Built-in model architectures, looked up by name."""

from collections.abc import Callable

from torch import nn
from torchvision import models

ModelFactory = Callable[[int], nn.Module]
"""Builds an untrained model for the given number of classes."""


def _resnet18_cifar(num_classes: int) -> nn.Module:
    """ResNet-18 adapted to 32x32 inputs.

    The ImageNet stem (a 7x7 stride-2 convolution followed by max-pooling) shrinks a 32x32 image
    to 8x8 before the first residual block, discarding most spatial detail. The standard CIFAR
    adaptation replaces it with a 3x3 stride-1 convolution and no pooling.
    """
    model: nn.Module = models.resnet18(num_classes=num_classes)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model


_REGISTRY: dict[str, ModelFactory] = {
    "resnet18": _resnet18_cifar,
}


def available() -> list[str]:
    """Names of all built-in models, sorted."""
    return sorted(_REGISTRY)


def build(name: str, num_classes: int) -> nn.Module:
    """Build an untrained built-in model by name."""
    try:
        factory = _REGISTRY[name]
    except KeyError:
        msg = f"Unknown model {name!r}. Available: {', '.join(available())}"
        raise ValueError(msg) from None
    return factory(num_classes)
