import torch
from torch import nn

from qia.analysis.weights import layer_spreads
from qia.models.registry import build


def test_one_channel_far_larger_than_the_rest_makes_per_tensor_much_worse() -> None:
    conv = nn.Conv2d(1, 4, 3, bias=False)
    with torch.no_grad():
        conv.weight.copy_(torch.randn(4, 1, 3, 3, generator=torch.Generator().manual_seed(0)))
        conv.weight[0] *= 100
    model = nn.Sequential(conv, nn.BatchNorm2d(4)).eval()

    (spread,) = layer_spreads(model)

    assert spread.range_ratio > 50
    assert spread.sqnr_per_channel_db - spread.sqnr_per_tensor_db > 20


def test_depthwise_convolutions_are_told_apart_from_regular_ones() -> None:
    model = nn.Sequential(
        nn.Conv2d(4, 4, 3, groups=4, bias=False),
        nn.BatchNorm2d(4),
        nn.Conv2d(4, 8, 1, bias=False),
        nn.BatchNorm2d(8),
    ).eval()

    assert [s.depthwise for s in layer_spreads(model)] == [True, False]


def test_every_convolution_of_the_built_in_models_is_analysed() -> None:
    resnet = layer_spreads(build("resnet18", 10).eval())
    mobilenet = layer_spreads(build("mobilenet_v2", 10).eval())

    assert (len(resnet), sum(s.depthwise for s in resnet)) == (20, 0)
    assert (len(mobilenet), sum(s.depthwise for s in mobilenet)) == (52, 17)
