"""Built-in model architectures, looked up by name."""

from collections.abc import Callable
from typing import cast

from torch import nn
from torchvision import models
from torchvision.ops.misc import Conv2dNormActivation

ModelFactory = Callable[[int], nn.Module]
"""Builds an untrained model for the given number of classes."""

# torchvision's MobileNetV2 stages as [expansion, channels, blocks, stride], with the
# 24-channel stage at stride 1 instead of 2.
_MOBILENET_V2_CIFAR_STAGES = [
    [1, 16, 1, 1],
    [6, 24, 2, 1],
    [6, 32, 3, 2],
    [6, 64, 4, 2],
    [6, 96, 3, 1],
    [6, 160, 3, 2],
    [6, 320, 1, 1],
]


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


def _mobilenet_v2_cifar(num_classes: int) -> nn.Module:
    """MobileNetV2 adapted to 32x32 inputs.

    The ImageNet version shrinks its input 32-fold, so a 32x32 image becomes a single pixel
    before the classifier. The standard CIFAR adaptation runs the first convolution and the
    first 24-channel stage at stride 1, shrinking 8-fold to a 4x4 final feature map.
    """
    model = models.mobilenet_v2(
        num_classes=num_classes, inverted_residual_setting=_MOBILENET_V2_CIFAR_STAGES
    )
    model.features[0] = Conv2dNormActivation(
        3, 32, kernel_size=3, stride=1, norm_layer=nn.BatchNorm2d, activation_layer=nn.ReLU6
    )
    return cast(nn.Module, model)


_REGISTRY: dict[str, ModelFactory] = {
    "resnet18": _resnet18_cifar,
    "mobilenet_v2": _mobilenet_v2_cifar,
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
