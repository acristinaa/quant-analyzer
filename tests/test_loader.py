"""Tests for resolving user-supplied models (FR1) and rejecting unsafe ones (NFR2)"""

from pathlib import Path

import numpy as np
import onnx
import pytest
import torch
from torch import nn

from qia.models import loader
from qia.models.loader import ResolvedModel, load_built_in, resolve_model
from qia.models.registry import build
from qia.models.train import save_checkpoint
from qia.runtime import create_session

IMAGE_SHAPE = (3, 32, 32)
NUM_CLASSES = 10


def _resolve(source: Path, tmp_path: Path, architecture: str | None = None) -> ResolvedModel:
    return resolve_model(
        source,
        tmp_path,
        image_shape=IMAGE_SHAPE,
        num_classes=NUM_CLASSES,
        architecture=architecture,
    )


def _logits_shape(path: Path) -> tuple[int, ...]:
    session = create_session(path, "cpu")
    batch = np.zeros((2, *IMAGE_SHAPE), dtype=np.float32)
    return tuple(session.run(None, {session.get_inputs()[0].name: batch})[0].shape)


def _export_external(path: Path, *, variable_batch: bool = True) -> Path:
    """An ONNX file as someone else might produce it: a different input name, its own design"""
    model = nn.Sequential(
        nn.Conv2d(3, 8, 3), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(8, NUM_CLASSES)
    ).eval()
    torch.onnx.export(
        model,
        (torch.zeros(1, *IMAGE_SHAPE),),
        str(path),
        input_names=["images"],
        dynamic_axes={"images": {0: "batch"}} if variable_batch else None,
        opset_version=17,
        dynamo=False,
    )
    return path


@pytest.fixture(scope="module")
def resnet() -> nn.Module:
    return build("resnet18", NUM_CLASSES)


# PyTorch files: weights for a built-in architecture only


def test_fr1_checkpoint_from_qia_train_resolves_to_a_runnable_onnx(
    resnet: nn.Module, tmp_path: Path
) -> None:
    checkpoint = tmp_path / "resnet18_seed0.pt"
    save_checkpoint(resnet, checkpoint, model_name="resnet18", metadata={"seed": 0})

    resolved = _resolve(checkpoint, tmp_path)

    assert resolved.name == "resnet18"
    assert _logits_shape(resolved.onnx_path) == (2, NUM_CLASSES)


def test_checkpoints_carry_their_pytorch_accuracy_as_a_reference(
    resnet: nn.Module, tmp_path: Path
) -> None:
    checkpoint = tmp_path / "resnet18_seed0.pt"
    save_checkpoint(resnet, checkpoint, model_name="resnet18", metadata={"test_accuracy": 0.9386})

    assert _resolve(checkpoint, tmp_path).reference_accuracy == 0.9386


def test_built_in_models_load_with_their_trained_weights(resnet: nn.Module, tmp_path: Path) -> None:
    checkpoint = tmp_path / "resnet18_seed0.pt"
    save_checkpoint(resnet, checkpoint, model_name="resnet18", metadata={})

    name, model = load_built_in(checkpoint, NUM_CLASSES)

    assert name == "resnet18"
    assert torch.equal(model.state_dict()["fc.weight"], resnet.state_dict()["fc.weight"])


def test_fr1_bare_weights_resolve_when_the_architecture_is_named(
    resnet: nn.Module, tmp_path: Path
) -> None:
    weights = tmp_path / "weights.pt"
    torch.save(resnet.state_dict(), weights)

    assert _resolve(weights, tmp_path, architecture="resnet18").name == "resnet18"


def test_bare_weights_without_an_architecture_are_rejected(
    resnet: nn.Module, tmp_path: Path
) -> None:
    weights = tmp_path / "weights.pt"
    torch.save(resnet.state_dict(), weights)

    with pytest.raises(ValueError, match="Cannot tell"):
        _resolve(weights, tmp_path)


def test_weights_for_a_different_class_count_are_rejected(tmp_path: Path) -> None:
    checkpoint = tmp_path / "five_classes.pt"
    save_checkpoint(build("resnet18", 5), checkpoint, model_name="resnet18", metadata={})

    with pytest.raises(ValueError, match="does not contain weights"):
        _resolve(checkpoint, tmp_path)


class _CreatesFileWhenUnpickled:
    """Stands in for a malicious model file: unpickling it calls open(), which creates a file"""

    def __init__(self, marker: Path) -> None:
        self.marker = marker

    def __reduce__(self) -> tuple[object, tuple[str, str]]:
        return (open, (str(self.marker), "w"))


def test_nfr2_a_file_that_runs_code_when_loaded_is_rejected_without_running(
    tmp_path: Path,
) -> None:
    marker = tmp_path / "code_ran"
    malicious = tmp_path / "model.pt"
    torch.save({"state_dict": _CreatesFileWhenUnpickled(marker)}, malicious)

    with pytest.raises(ValueError, match="more than weights"):
        _resolve(malicious, tmp_path)
    assert not marker.exists()

    # Control: loading the same file unsafely does run its code, so the test file is genuine
    torch.load(malicious, weights_only=False)
    assert marker.exists()


# ONNX files: accepted from any source after validation


def test_fr1_onnx_from_any_source_is_used_as_is(tmp_path: Path) -> None:
    external = _export_external(tmp_path / "their_model.onnx")

    assert _resolve(external, tmp_path) == ResolvedModel("their_model", external)
    assert _logits_shape(external) == (2, NUM_CLASSES)


def test_onnx_with_a_fixed_batch_size_is_rejected(tmp_path: Path) -> None:
    fixed = _export_external(tmp_path / "fixed.onnx", variable_batch=False)

    with pytest.raises(ValueError, match="variable batch size"):
        _resolve(fixed, tmp_path)


def test_onnx_that_is_not_a_model_is_rejected(tmp_path: Path) -> None:
    garbage = tmp_path / "garbage.onnx"
    garbage.write_bytes(b"not a model")

    with pytest.raises(ValueError, match="not a valid ONNX model"):
        _resolve(garbage, tmp_path)


def test_oversized_onnx_is_rejected_before_parsing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # garbage that would fail parsing: getting the size error proves size is checked first
    oversized = tmp_path / "huge.onnx"
    oversized.write_bytes(b"x" * 200)
    monkeypatch.setattr(loader, "MAX_ONNX_BYTES", 100)

    with pytest.raises(ValueError, match="limit"):
        _resolve(oversized, tmp_path)


def test_onnx_referencing_separate_weight_files_is_rejected(tmp_path: Path) -> None:
    external = _export_external(tmp_path / "source.onnx")
    split = tmp_path / "split.onnx"
    onnx.save_model(
        onnx.load(str(external)),
        str(split),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location="weights.bin",
        size_threshold=0,
    )

    with pytest.raises(ValueError, match="separate files"):
        _resolve(split, tmp_path)


def test_unsupported_and_missing_files_are_rejected(tmp_path: Path) -> None:
    text = tmp_path / "model.txt"
    text.write_text("not a model")

    with pytest.raises(ValueError, match="Unsupported"):
        _resolve(text, tmp_path)
    with pytest.raises(FileNotFoundError):
        _resolve(tmp_path / "missing.onnx", tmp_path)


def test_onnx_whose_image_size_differs_from_the_dataset_is_rejected(tmp_path: Path) -> None:
    external = _export_external(tmp_path / "their_model.onnx")

    with pytest.raises(ValueError, match="expects 3x32x32 images"):
        resolve_model(external, tmp_path, image_shape=(3, 64, 64), num_classes=NUM_CLASSES)
