"""Tests for the timing procedure and its statistics"""

from collections.abc import Iterable

import pytest

from qia.evaluation.latency import Timings, time_calls


class _FakeTimer:
    """A clock that only advances when the timed call runs, by a scripted duration"""

    def __init__(self, durations_ms: Iterable[float]) -> None:
        self._durations = iter(durations_ms)
        self.now_ns = 0
        self.calls = 0

    def clock(self) -> int:
        return self.now_ns

    def call(self) -> None:
        self.calls += 1
        self.now_ns += round(next(self._durations) * 1e6)


def test_warmup_calls_run_but_are_not_recorded() -> None:
    timer = _FakeTimer([100.0, 100.0, 1.0, 2.0, 3.0])

    timings = time_calls(timer.call, warmup=2, iterations=3, clock=timer.clock)

    assert timer.calls == 5
    assert timings.raw_ms == (1.0, 2.0, 3.0)


def test_percentiles_are_exact_on_a_known_array() -> None:
    timings = Timings(tuple(float(ms) for ms in range(1, 101)))

    assert timings.p50_ms == pytest.approx(50.5)
    assert timings.p95_ms == pytest.approx(95.05)


def test_throughput_counts_every_image_in_every_timed_call() -> None:
    # Four calls of 10 ms, 64 images each: 256 images in 0.04 s.
    timings = Timings((10.0, 10.0, 10.0, 10.0))

    assert timings.throughput(batch_size=64) == pytest.approx(6_400)


def test_time_calls_rejects_zero_iterations() -> None:
    with pytest.raises(ValueError, match="iterations"):
        time_calls(lambda: None, warmup=0, iterations=0)
