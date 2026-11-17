import sqlite3
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest

from qia.evaluation.latency import Timings
from qia.storage.store import Measurement, ResultStore, RunInfo, Skip

RUN = RunInfo(
    git_commit="abc1234",
    seed=0,
    cpu_model="Test CPU",
    physical_cores=6,
    gpu_model=None,
    torch_version="2.13.0",
    onnxruntime_version="1.31.0",
    tensorrt_version=None,
)
MEASUREMENT = Measurement(
    model="resnet18",
    config="static_per_channel",
    target="cpu",
    repeat_idx=0,
    accuracy=0.9386,
    size_bytes=11_300_000,
    latency=Timings((1.0, 2.0, 3.0)),
    throughput=Timings((10.0, 12.0)),
    throughput_batch=64,
)


def test_fr8_measurements_round_trip_with_raw_timings_after_reopening(tmp_path: Path) -> None:
    path = tmp_path / "results.db"
    with ResultStore(path) as store:
        run_id = store.start_run(RUN)
        store.record(run_id, MEASUREMENT)

    with ResultStore(path) as store:
        assert store.measurements(run_id) == [MEASUREMENT]


def test_invalid_measurements_keep_their_numbers_and_reason(tmp_path: Path) -> None:
    invalid = replace(MEASUREMENT, invalid_reason="2 nodes ran on CPUExecutionProvider")
    with ResultStore(tmp_path / "results.db") as store:
        run_id = store.start_run(RUN)
        store.record(run_id, invalid)

        assert store.measurements(run_id) == [invalid]


def test_fr6_skipped_targets_are_recorded_with_their_reason(tmp_path: Path) -> None:
    skip = Skip("resnet18", "fp32", "gpu", "TensorRT is not available on this machine")
    with ResultStore(tmp_path / "results.db") as store:
        run_id = store.start_run(RUN)
        store.record_skip(run_id, skip)

        assert store.skips(run_id) == [skip]
        assert store.measurements(run_id) == []


def test_the_same_measurement_cannot_be_stored_twice(tmp_path: Path) -> None:
    path = tmp_path / "results.db"
    with ResultStore(path) as store:
        run_id = store.start_run(RUN)
        store.record(run_id, MEASUREMENT)
        with pytest.raises(sqlite3.IntegrityError):
            store.record(run_id, MEASUREMENT)

    with closing(sqlite3.connect(path)) as db:
        (count,) = db.execute("SELECT COUNT(*) FROM measurements").fetchone()
    assert count == 1


def test_measurements_must_belong_to_an_existing_run(tmp_path: Path) -> None:
    with ResultStore(tmp_path / "results.db") as store, pytest.raises(sqlite3.IntegrityError):
        store.record(999, MEASUREMENT)


def test_fr8_each_number_is_traceable_to_its_commit_with_plain_sql(tmp_path: Path) -> None:
    path = tmp_path / "results.db"
    with ResultStore(path) as store:
        run_id = store.start_run(RUN)
        store.record(run_id, MEASUREMENT)

    with closing(sqlite3.connect(path)) as db:
        row = db.execute(
            """SELECT runs.git_commit, runs.onnxruntime_version, measurements.accuracy
               FROM measurements JOIN runs USING (run_id)
               WHERE measurements.target = 'cpu'"""
        ).fetchone()
    assert row == ("abc1234", "1.31.0", 0.9386)


def test_validity_check_2_invalidates_results_whose_accuracy_differs_across_repeats(
    tmp_path: Path,
) -> None:
    consistent = [replace(MEASUREMENT, repeat_idx=i) for i in range(2)]
    drifting = [
        replace(MEASUREMENT, config="dynamic", repeat_idx=i, accuracy=0.90 + i / 100)
        for i in range(2)
    ]
    with ResultStore(tmp_path / "results.db") as store:
        run_id = store.start_run(RUN)
        for measurement in consistent + drifting:
            store.record(run_id, measurement)

        assert store.invalidate_inconsistent_repeats(run_id) == 2
        outcomes = {(m.config, m.invalid_reason) for m in store.measurements(run_id)}

    assert outcomes == {
        ("static_per_channel", None),
        ("dynamic", "accuracy differs across repeats"),
    }


def test_latest_run_is_the_most_recently_started(tmp_path: Path) -> None:
    with ResultStore(tmp_path / "results.db") as store:
        store.start_run(RUN)
        second = store.start_run(RUN)

        assert store.latest_run_id() == second


def test_per_image_results_round_trip_and_the_first_repeat_is_the_one_compared(
    tmp_path: Path,
) -> None:
    first = replace(MEASUREMENT, correct=(True, False, True))
    second = replace(MEASUREMENT, repeat_idx=1, correct=(True, True, True))
    without = replace(MEASUREMENT, config="dynamic")
    with ResultStore(tmp_path / "results.db") as store:
        run_id = store.start_run(RUN)
        for measurement in (first, second, without):
            store.record(run_id, measurement)

        assert store.measurements(run_id) == [first, second, without]
        assert store.correctness(run_id) == {
            ("resnet18", "static_per_channel", "cpu"): (True, False, True)
        }
