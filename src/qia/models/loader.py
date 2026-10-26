import pickle
from dataclasses import dataclass
from pathlib import Path

import onnx
import torch

from qia.models.registry import available, build
from qia.quantize.onnx import export_onnx

MAX_ONNX_BYTES = 500 * 10**6
"""Checked before parsing: an order of magnitude above the largest built-in model (45 MB)."""
_IMAGE_INPUT_RANK = 4  # (batch, channels, height, width)


@dataclass(frozen=True)
class ResolvedModel:
    """A model ready for quantization: a name for the results, and its FP32 ONNX file"""

    name: str
    onnx_path: Path


def resolve_model(
    source: Path,
    workdir: Path,
    *,
    image_shape: tuple[int, int, int],
    num_classes: int,
    architecture: str | None = None,
) -> ResolvedModel:
    """Validate ``source`` and return it as an FP32 ONNX file.

    ``.onnx`` files are accepted from any source after size and structure checks, and used as
    they are. ``.pt`` and ``.pth`` files are read as weights for a built-in architecture without
    executing anything they contain, then exported to ``workdir``. The architecture is read from
    checkpoints written by ``qia train``; for bare weights it must be given as ``architecture``.
    """
    if not source.is_file():
        msg = f"Model file not found: {source}"
        raise FileNotFoundError(msg)
    suffix = source.suffix.lower()

    if suffix == ".onnx":
        _validate_onnx(source)
        return ResolvedModel(source.stem, source)

    if suffix in {".pt", ".pth"}:
        name, state_dict = _load_weights(source, architecture)
        model = build(name, num_classes)
        try:
            model.load_state_dict(state_dict)
        except RuntimeError as error:
            msg = f"{source.name} does not contain weights for {name} with {num_classes} classes"
            raise ValueError(msg) from error
        onnx_path = workdir / f"{name}_fp32.onnx"
        export_onnx(model, onnx_path, image_shape)
        return ResolvedModel(name, onnx_path)

    msg = f"Unsupported model file {source.name}: expected .onnx, .pt or .pth"
    raise ValueError(msg)


def _load_weights(path: Path, architecture: str | None) -> tuple[str, dict[str, torch.Tensor]]:
    """Read tensors from ``path`` without executing anything it contains
    ``weights_only=True`` restricts unpickling to tensors and plain containers. A file that tries
    to build any other object, which is how a malicious file runs code, is rejected instead
    """
    try:
        content = torch.load(path, weights_only=True, map_location="cpu")
    except pickle.UnpicklingError as error:
        msg = f"{path.name} contains more than weights and was not loaded"
        raise ValueError(msg) from error

    if isinstance(content, dict) and "state_dict" in content:
        name = architecture or content.get("model")
        state_dict = content["state_dict"]
    else:
        name, state_dict = architecture, content
    if not isinstance(name, str) or name not in available():
        msg = (
            f"Cannot tell which built-in architecture {path.name} belongs to; "
            f"pass one of: {', '.join(available())}"
        )
        raise ValueError(msg)
    return name, state_dict


def _validate_onnx(path: Path) -> None:
    """Reject files that are too large, malformed, reference other files, or are not classifiers
    with one image input of fixed size and variable batch"""
    size = path.stat().st_size
    if size > MAX_ONNX_BYTES:
        msg = f"{path.name} is {size / 1e6:.0f} MB; the limit is {MAX_ONNX_BYTES / 1e6:.0f} MB"
        raise ValueError(msg)

    try:
        model = onnx.load(str(path), load_external_data=False)
    except Exception as error:
        msg = f"{path.name} is not a valid ONNX model"
        raise ValueError(msg) from error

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
