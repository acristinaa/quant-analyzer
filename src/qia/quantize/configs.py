from dataclasses import dataclass
from typing import Literal

from qia.runtime import Target

Calibration = Literal["minmax", "entropy"]


@dataclass(frozen=True)
class QuantConfig:
    """one way of quantizing a model, independent of the target it runs on"""

    name: str
    static: bool  # static: activation ranges from calibration, dynamic: computed during inference
    per_channel: (
        bool  # one scale per output channel of each weight tensor instead of one per tensor
    )
    calibration: Calibration = "minmax"

    def supports(self, target: Target) -> bool:
        """dynamic quantization runs on the cpu only, tensorrt does not execute its operators"""
        return self.static or target == "cpu"


CONFIGS: dict[str, QuantConfig] = {
    "dynamic": QuantConfig("dynamic", static=False, per_channel=False),
    "static_per_tensor": QuantConfig("static_per_tensor", static=True, per_channel=False),
    "static_per_channel": QuantConfig("static_per_channel", static=True, per_channel=True),
    "static_per_tensor_entropy": QuantConfig(
        "static_per_tensor_entropy", static=True, per_channel=False, calibration="entropy"
    ),
    "static_per_channel_entropy": QuantConfig(
        "static_per_channel_entropy", static=True, per_channel=True, calibration="entropy"
    ),
}
