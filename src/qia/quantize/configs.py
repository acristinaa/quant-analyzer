"""Post-training quantization configurations, looked up by name"""

from dataclasses import dataclass
from typing import Literal

from qia.runtime import Target

Calibration = Literal["minmax", "entropy"]


@dataclass(frozen=True)
class QuantConfig:
    """One way of quantizing a model, independent of the target it runs on"""

    name: str
    static: bool
    """Static: activation ranges come from calibration. Dynamic: computed during inference"""
    per_channel: bool
    """One scale per output channel of each weight tensor, instead of one per tensor"""
    calibration: Calibration = "minmax"

    def supports(self, target: Target) -> bool:
        """Dynamic quantization runs on the CPU only: TensorRT does not execute its operators"""
        return self.static or target == "cpu"


CONFIGS: dict[str, QuantConfig] = {
    "dynamic": QuantConfig("dynamic", static=False, per_channel=False),
    "static_per_tensor": QuantConfig("static_per_tensor", static=True, per_channel=False),
    "static_per_channel": QuantConfig("static_per_channel", static=True, per_channel=True),
}
