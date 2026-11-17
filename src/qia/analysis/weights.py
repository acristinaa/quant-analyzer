import csv
from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import torch
from torch import nn


@dataclass(frozen=True)
class LayerSpread:
    """how differently one convolution's output channels are scaled, after folding batch norm"""

    layer: str
    depthwise: bool
    channels: int
    range_ratio: float  # largest channel weight range over the median channel's
    sqnr_per_tensor_db: float  # median over channels, one shared 8-bit scale
    sqnr_per_channel_db: float  # median over channels, one 8-bit scale per channel


def layer_spreads(model: nn.Module) -> list[LayerSpread]:
    """per-tensor vs per-channel weight quantization of each convolution with batch norm"""
    spreads: list[LayerSpread] = []
    with torch.no_grad():
        for name, conv, norm in _conv_norm_pairs(model):
            weights = _folded(conv, norm)
            ranges = weights.reshape(weights.shape[0], -1).abs().amax(dim=1)
            spreads.append(
                LayerSpread(
                    layer=name,
                    depthwise=conv.groups > 1 and conv.groups == conv.in_channels,
                    channels=weights.shape[0],
                    range_ratio=float(ranges.max() / ranges.median().clamp(min=1e-12)),
                    sqnr_per_tensor_db=_channel_sqnr_db(weights, per_channel=False),
                    sqnr_per_channel_db=_channel_sqnr_db(weights, per_channel=True),
                )
            )
    return spreads


def write_spreads(spreads: Sequence[LayerSpread], path: Path) -> None:
    """one row per convolution"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=[f.name for f in fields(LayerSpread)])
        writer.writeheader()
        for spread in spreads:
            row = asdict(spread)
            writer.writerow({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()})


def _conv_norm_pairs(model: nn.Module) -> list[tuple[str, nn.Conv2d, nn.BatchNorm2d]]:
    """each convolution with the batch norm registered right after it"""
    pairs: list[tuple[str, nn.Conv2d, nn.BatchNorm2d]] = []
    previous: tuple[str, nn.Conv2d] | None = None
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            previous = (name, module)
        elif isinstance(module, nn.BatchNorm2d) and previous is not None:
            pairs.append((previous[0], previous[1], module))
            previous = None
    return pairs


def _folded(conv: nn.Conv2d, norm: nn.BatchNorm2d) -> torch.Tensor:
    """convolution weights with the batch norm scale folded in, as onnx runtime quantizes them"""
    if norm.running_var is None:
        msg = "batch norm without running statistics cannot be folded"
        raise ValueError(msg)
    gamma = norm.weight if norm.weight is not None else torch.ones_like(norm.running_var)
    scale = gamma / torch.sqrt(norm.running_var + norm.eps)
    return conv.weight * scale.reshape(-1, 1, 1, 1)


def _channel_sqnr_db(weights: torch.Tensor, *, per_channel: bool) -> float:
    """median over output channels of signal to quantization noise, symmetric 8-bit"""
    flat = weights.reshape(weights.shape[0], -1)
    max_abs = flat.abs().amax(dim=1, keepdim=True)
    if not per_channel:
        max_abs = max_abs.max().expand_as(max_abs)
    scale = (max_abs / 127).clamp(min=1e-12)
    quantized = (flat / scale).round().clamp(-127, 127) * scale
    signal = flat.pow(2).sum(dim=1).clamp(min=1e-20)
    noise = (flat - quantized).pow(2).sum(dim=1).clamp(min=1e-20)
    return float((10 * torch.log10(signal / noise)).median())
