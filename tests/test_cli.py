import csv
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
import torch
from PIL import Image
from torch import nn

from qia.cli import main
from qia.evaluation import harness
from qia.quantize.configs import CONFIGS
from qia.quantize.onnx import export_onnx


def _image_folder(root: Path) -> Path:
    """twenty small images in two classes, as a user's own labelled dataset"""
    for label in range(2):
        class_dir = root / f"class_{label}"
        class_dir.mkdir(parents=True)
        for i in range(10):
            Image.new("RGB", (32, 32), color=(label * 200, i * 20, 50)).save(class_dir / f"{i}.png")
    return root


def _external_onnx(path: Path) -> Path:
    """an untrained two-class model for the image folder's 224x224 input"""
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Conv2d(3, 8, 3, stride=4, bias=False),
        nn.BatchNorm2d(8),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(8, 2),
    ).eval()
    export_onnx(model, path, (3, 224, 224))
    return path


def test_nfr4_qia_run_benchmarks_an_external_model_on_a_user_dataset_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # gpu fixed as unavailable, so the test means the same on a machine with tensorrt
    monkeypatch.setattr(harness, "_available_providers", lambda: {"CPUExecutionProvider"})
    database = tmp_path / "results.db"

    main(
        [
            "run",
            "--model",
            str(_external_onnx(tmp_path / "their_model.onnx")),
            "--dataset",
            str(_image_folder(tmp_path / "images")),
            "--repeats",
            "1",
            "--workdir",
            str(tmp_path / "work"),
            "--db",
            str(database),
        ]
    )

    with closing(sqlite3.connect(database)) as db:
        rows = db.execute(
            "SELECT target, status, COUNT(*) FROM measurements GROUP BY target, status"
        ).fetchall()
    cells = 1 + len(CONFIGS)
    assert sorted(rows) == [("cpu", "ok", cells), ("gpu", "skipped", cells)]


def test_qia_compare_tests_the_configurations_of_a_stored_run_against_each_other(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(harness, "_available_providers", lambda: {"CPUExecutionProvider"})
    database = tmp_path / "results.db"
    main(
        [
            "run",
            "--model",
            str(_external_onnx(tmp_path / "their_model.onnx")),
            "--dataset",
            str(_image_folder(tmp_path / "images")),
            "--repeats",
            "1",
            "--workdir",
            str(tmp_path / "work"),
            "--db",
            str(database),
        ]
    )

    main(["compare", "--db", str(database), "--out", str(tmp_path / "out")])

    with (tmp_path / "out" / "significance.csv").open() as file:
        rows = list(csv.DictReader(file))
    # five configurations against fp32, plus four pairs of static ones one setting apart
    assert len(rows) == 9
    assert all(row["model"] == "their_model" and row["target"] == "cpu" for row in rows)


def test_fr10_qia_demo_compares_fp32_and_int8_and_draws_the_charts(tmp_path: Path) -> None:
    out = tmp_path / "demo"

    main(
        [
            "demo",
            "--model",
            str(_external_onnx(tmp_path / "their_model.onnx")),
            "--dataset",
            str(_image_folder(tmp_path / "images")),
            "--out",
            str(out),
        ]
    )

    charts = {path.name for path in out.glob("*.png")}
    assert charts == {"accuracy_vs_latency.png", "speedup.png", "size.png"}
    with closing(sqlite3.connect(out / "demo.db")) as db:
        rows = db.execute("SELECT config, status FROM measurements").fetchall()
    assert sorted(rows) == [("fp32", "ok"), ("static_per_channel", "ok")]
