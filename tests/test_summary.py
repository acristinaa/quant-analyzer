import csv
from dataclasses import replace
from pathlib import Path

import pytest

from qia.analysis.summary import Summary, pareto_front, summarize, write_csv
from qia.evaluation.latency import Timings
from qia.storage.store import Measurement

BASE = Measurement(
    model="resnet18",
    config="static_per_channel",
    target="cpu",
    repeat_idx=0,
    accuracy=0.9386,
    size_bytes=11_300_000,
    latency=Timings((1.0, 1.0, 1.0)),
    throughput=Timings((10.0, 10.0)),
    throughput_batch=64,
)


def _point(config: str, latency: float, accuracy: float) -> Summary:
    return Summary(
        model="resnet18",
        config=config,
        target="cpu",
        repeats=3,
        accuracy=accuracy,
        latency_p50_ms=latency,
        latency_p50_min_ms=latency,
        latency_p50_max_ms=latency,
        latency_p95_ms=latency,
        throughput_ips=1.0,
        throughput_min_ips=1.0,
        throughput_max_ips=1.0,
        size_mb=1.0,
    )


def test_summaries_are_medians_of_valid_repeats_with_their_range() -> None:
    repeats = [
        replace(BASE, repeat_idx=0, latency=Timings((1.0,))),
        replace(BASE, repeat_idx=1, latency=Timings((3.0,))),
        replace(BASE, repeat_idx=2, latency=Timings((2.0,))),
        replace(BASE, repeat_idx=3, latency=Timings((99.0,)), invalid_reason="placement"),
    ]

    (summary,) = summarize(repeats)

    assert summary.repeats == 3
    assert summary.latency_p50_ms == 2.0
    assert (summary.latency_p50_min_ms, summary.latency_p50_max_ms) == (1.0, 3.0)
    assert summary.throughput_ips == pytest.approx(6_400)
    assert summary.size_mb == pytest.approx(11.3)


def test_pareto_front_keeps_only_configurations_nothing_beats_on_both_counts() -> None:
    fp32 = _point("fp32", latency=3.0, accuracy=0.940)
    fast = _point("per_tensor", latency=1.0, accuracy=0.938)
    slower_not_better = _point("per_channel", latency=1.1, accuracy=0.938)
    accurate = _point("per_channel_entropy", latency=1.5, accuracy=0.940)

    front = pareto_front([fp32, fast, slower_not_better, accurate])

    assert [s.config for s in front] == ["per_tensor", "per_channel_entropy"]


def test_csv_has_one_row_per_summary_and_every_field(tmp_path: Path) -> None:
    path = tmp_path / "summary.csv"
    write_csv([_point("fp32", 3.0, 0.94), _point("per_tensor", 1.0, 0.938)], path)

    with path.open() as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 2
    assert rows[1]["config"] == "per_tensor"
    assert set(rows[0]) == set(Summary.__dataclass_fields__)
