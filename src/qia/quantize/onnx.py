"""FP32 export to ONNX, and INT8 quantization in the format each target executes natively"""

import tempfile
from pathlib import Path

import numpy as np
import numpy.typing as npt
import torch
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
from torch import nn
from torch.utils.data import DataLoader, Dataset

from qia.data.base import Sample
from qia.quantize.configs import QuantConfig
from qia.runtime import Target

INPUT_NAME = "input"
OPSET = 17
_CALIBRATION_METHODS = {"minmax": CalibrationMethod.MinMax, "entropy": CalibrationMethod.Entropy}


def export_onnx(model: nn.Module, path: Path, image_shape: tuple[int, int, int]) -> None:
    """Export ``model`` to FP32 ONNX with a variable batch dimension"""
    model.eval()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        (torch.zeros(1, *image_shape),),
        str(path),
        input_names=[INPUT_NAME],
        output_names=["logits"],
        dynamic_axes={INPUT_NAME: {0: "batch"}, "logits": {0: "batch"}},
        opset_version=OPSET,
        dynamo=False,
    )


def quantize(
    fp32_path: Path,
    output_path: Path,
    config: QuantConfig,
    target: Target,
    calibration: Dataset[Sample],
) -> None:
    """Write an INT8 version of ``fp32_path`` in ``target``'s format (docs/PROTOCOL.md, Targets).

    Static configurations collect activation ranges from ``calibration`` only, never from test
    data. Dynamic configurations ignore it
    """
    if not config.supports(target):
        msg = f"{config.name} quantization is not supported on the {target} target"
        raise ValueError(msg)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not config.static:
        # ONNX Runtime's CPU integer convolution (ConvInteger) takes unsigned 8-bit weights.
        quantize_dynamic(
            fp32_path, output_path, weight_type=QuantType.QUInt8, per_channel=config.per_channel
        )
        return

    with tempfile.TemporaryDirectory() as tmp:
        prepared = Path(tmp) / "prepared.onnx"
        quant_pre_process(str(fp32_path), str(prepared))
        quantize_static(
            prepared,
            output_path,
            _CalibrationReader(calibration),
            quant_format=QuantFormat.QDQ,
            per_channel=config.per_channel,
            activation_type=QuantType.QUInt8 if target == "cpu" else QuantType.QInt8,
            weight_type=QuantType.QInt8,
            calibrate_method=_CALIBRATION_METHODS[config.calibration],
            extra_options=_format_options(target),
        )


def _format_options(target: Target) -> dict[str, bool]:
    if target == "cpu":
        # U8S8: unsigned activations with a zero point, signed symmetric weights
        return {"WeightSymmetric": True}
    # S8S8 for TensorRT: symmetric throughout, biases kept in FP32
    return {"WeightSymmetric": True, "ActivationSymmetric": True, "QuantizeBias": False}


class _CalibrationReader(CalibrationDataReader):  # type: ignore[misc]
    """Feeds calibration images to ONNX Runtime's calibrator, one batch at a time"""

    def __init__(self, dataset: Dataset[Sample], batch_size: int = 100) -> None:
        self._batches = iter(DataLoader(dataset, batch_size=batch_size))

    def get_next(self) -> dict[str, npt.NDArray[np.float32]] | None:
        batch = next(self._batches, None)
        return None if batch is None else {INPUT_NAME: batch[0].numpy()}
