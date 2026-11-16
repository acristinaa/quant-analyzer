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
    create_calibrator,
    quantize_dynamic,
    quantize_static,
)
from onnxruntime.quantization.calibrate import save_tensors_data
from onnxruntime.quantization.shape_inference import quant_pre_process
from torch import nn
from torch.utils.data import DataLoader, Dataset

from qia.data.base import Sample
from qia.quantize.configs import QuantConfig
from qia.runtime import Target, input_spec

INPUT_NAME = "input"  # input name of models exported by this tool, others are read via input_spec
OPSET = 17
ENTROPY_HISTOGRAM_BINS = 4096  # 16 histogram bins per quantized level, as in tensorrt's calibrator
ENTROPY_QUANTIZED_BINS = 256  # levels of an 8-bit quantizer across the two-sided histogram
_CALIBRATION_METHODS = {"minmax": CalibrationMethod.MinMax, "entropy": CalibrationMethod.Entropy}


def export_onnx(model: nn.Module, path: Path, image_shape: tuple[int, int, int]) -> None:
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
    if not config.supports(target):
        msg = f"{config.name} quantization is not supported on the {target} target"
        raise ValueError(msg)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not config.static:
        # onnx runtime's cpu integer convolution (ConvInteger) takes unsigned 8-bit weights
        quantize_dynamic(
            fp32_path, output_path, weight_type=QuantType.QUInt8, per_channel=config.per_channel
        )
        return

    input_name, _ = input_spec(fp32_path)
    with tempfile.TemporaryDirectory() as tmp:
        prepared = Path(tmp) / "prepared.onnx"
        quant_pre_process(str(fp32_path), str(prepared))
        reader = _CalibrationReader(calibration, input_name)
        ranges = None
        if config.calibration == "entropy":
            ranges = Path(tmp) / "ranges.json"
            _write_entropy_ranges(prepared, reader, ranges)
        quantize_static(
            prepared,
            output_path,
            None if ranges is not None else reader,
            quant_format=QuantFormat.QDQ,
            per_channel=config.per_channel,
            activation_type=QuantType.QUInt8 if target == "cpu" else QuantType.QInt8,
            weight_type=QuantType.QInt8,
            calibrate_method=_CALIBRATION_METHODS[config.calibration],
            calibration_cache_path=ranges,
            extra_options=_format_options(target),
        )


def _write_entropy_ranges(model: Path, reader: CalibrationDataReader, ranges: Path) -> None:
    """activation ranges from entropy calibration on a histogram fine enough to clip"""
    # quantize_static builds the histogram with as many bins as quantized levels (128), which
    # leaves the search one candidate, the full range, and makes entropy identical to min-max
    calibrator = create_calibrator(
        model,
        augmented_model_path=str(ranges.with_suffix(".onnx")),
        calibrate_method=CalibrationMethod.Entropy,
        extra_options={
            "num_bins": ENTROPY_HISTOGRAM_BINS,
            "num_quantized_bins": ENTROPY_QUANTIZED_BINS,
        },
    )
    calibrator.collect_data(reader)
    save_tensors_data(calibrator.compute_data(), ranges)


def _format_options(target: Target) -> dict[str, bool]:
    if target == "cpu":
        # u8s8: unsigned activations with a zero point, signed symmetric weights
        return {"WeightSymmetric": True}
    # s8s8 for tensorrt: symmetric throughout, biases kept in fp32
    return {"WeightSymmetric": True, "ActivationSymmetric": True, "QuantizeBias": False}


class _CalibrationReader(CalibrationDataReader):  # type: ignore[misc]
    """feeds calibration images to onnx runtime's calibrator, one batch at a time"""

    def __init__(self, dataset: Dataset[Sample], input_name: str, batch_size: int = 100) -> None:
        self._batches = iter(DataLoader(dataset, batch_size=batch_size))
        self._input_name = input_name

    def get_next(self) -> dict[str, npt.NDArray[np.float32]] | None:
        batch = next(self._batches, None)
        return None if batch is None else {self._input_name: batch[0].numpy()}
