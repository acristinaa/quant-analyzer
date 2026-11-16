import pickle
from dataclasses import dataclass
from pathlib import Path

import onnx
import torch
from torch import nn

from qia.models.registry import available, build
from qia.quantize.onnx import export_onnx

MAX_ONNX_BYTES = 500 * 10**6  # an order of magnitude above the largest built-in model (45 MB)
_IMAGE_INPUT_RANK = 4  # (batch, channels, height, width)


@dataclass(frozen=True)
class ResolvedModel:
    """a model ready for quantization: a name for the results and its fp32 onnx file"""

    name: str
    onnx_path: Path
    reference_accuracy: float | None = None  # pytorch test accuracy, if the checkpoint records it


@dataclass(frozen=True)
class _Weights:
    architecture: str
    state_dict: dict[str, torch.Tensor]
    reference_accuracy: float | None


def resolve_model(
    source: Path,
    workdir: Path,
    *,
    image_shape: tuple[int, int, int],
    num_classes: int,
    architecture: str | None = None,
) -> ResolvedModel:
    """validate ``source`` and return it as an fp32 onnx file"""
    if not source.is_file():
        msg = f"Model file not found: {source}"
        raise FileNotFoundError(msg)
    suffix = source.suffix.lower()

    # onnx is accepted from any source after validation, and used as it is
    if suffix == ".onnx":
        _validate_onnx(source, image_shape)
        return ResolvedModel(source.stem, source)

    # pytorch files are only ever read as weights for a built-in architecture (constraint C3)
    if suffix in {".pt", ".pth"}:
        weights = _load_weights(source, architecture)
        model = _build(weights, source.name, num_classes)
        onnx_path = workdir / f"{weights.architecture}_fp32.onnx"
        export_onnx(model, onnx_path, image_shape)
        return ResolvedModel(weights.architecture, onnx_path, weights.reference_accuracy)

    msg = f"Unsupported model file {source.name}: expected .onnx, .pt or .pth"
    raise ValueError(msg)


def load_built_in(
    source: Path, num_classes: int, architecture: str | None = None
) -> tuple[str, nn.Module]:
    """a built-in architecture with its weights read safely from a pytorch file"""
    weights = _load_weights(source, architecture)
    return weights.architecture, _build(weights, source.name, num_classes)


def _build(weights: _Weights, file_name: str, num_classes: int) -> nn.Module:
    model = build(weights.architecture, num_classes)
    try:
        model.load_state_dict(weights.state_dict)
    except RuntimeError as error:
        msg = (
            f"{file_name} does not contain weights for {weights.architecture} "
            f"with {num_classes} classes"
        )
        raise ValueError(msg) from error
    return model


def _load_weights(path: Path, architecture: str | None) -> _Weights:
    """read tensors from ``path`` without executing anything it contains"""
    # weights_only=True restricts unpickling to tensors and plain containers, building any other
    # object, which is how a malicious file runs code, raises instead
    try:
        content = torch.load(path, weights_only=True, map_location="cpu")
    except pickle.UnpicklingError as error:
        msg = f"{path.name} contains more than weights and was not loaded"
        raise ValueError(msg) from error

    reference: float | None = None
    if isinstance(content, dict) and "state_dict" in content:
        # a checkpoint written by qia train: it names its architecture and records its accuracy
        name = architecture or content.get("model")
        state_dict = content["state_dict"]
        recorded = content.get("metadata", {}).get("test_accuracy")
        reference = recorded if isinstance(recorded, float) else None
    else:
        name, state_dict = architecture, content
    if not isinstance(name, str) or name not in available():
        msg = (
            f"Cannot tell which built-in architecture {path.name} belongs to; "
            f"pass one of: {', '.join(available())}"
        )
        raise ValueError(msg)
    return _Weights(name, state_dict, reference)


def _validate_onnx(path: Path, image_shape: tuple[int, int, int]) -> None:
    """reject files that are too large, malformed, split across files or not image classifiers"""
    size = path.stat().st_size
    if size > MAX_ONNX_BYTES:
        msg = f"{path.name} is {size / 1e6:.0f} MB; the limit is {MAX_ONNX_BYTES / 1e6:.0f} MB"
        raise ValueError(msg)

    try:
        model = onnx.load(str(path), load_external_data=False)
    except Exception as error:  # any failure to parse untrusted input means rejection
        msg = f"{path.name} is not a valid ONNX model"
        raise ValueError(msg) from error

    # separate weight files could point anywhere on disk, built-in models never use them
    if any(t.data_location == onnx.TensorProto.EXTERNAL for t in model.graph.initializer):
        msg = f"{path.name} stores weights in separate files, which this tool does not load"
        raise ValueError(msg)

    try:
        onnx.checker.check_model(model)
    except onnx.checker.ValidationError as error:
        msg = f"{path.name} is not a valid ONNX model"
        raise ValueError(msg) from error

    initializer_names = {t.name for t in model.graph.initializer}
    inputs = [i for i in model.graph.input if i.name not in initializer_names]
    dims = list(inputs[0].type.tensor_type.shape.dim) if len(inputs) == 1 else []
    batch_is_variable = bool(dims) and dims[0].dim_value == 0
    image_is_fixed = all(d.dim_value > 0 for d in dims[1:])
    if len(dims) != _IMAGE_INPUT_RANK or not batch_is_variable or not image_is_fixed:
        msg = (
            f"{path.name} must have one image input shaped (batch, channels, height, width), "
            "with a variable batch size and a fixed image size"
        )
        raise ValueError(msg)

    model_image = tuple(d.dim_value for d in dims[1:])
    if model_image != image_shape:
        found = "x".join(map(str, model_image))
        expected = "x".join(map(str, image_shape))
        msg = f"{path.name} expects {found} images, the dataset provides {expected}"
        raise ValueError(msg)
