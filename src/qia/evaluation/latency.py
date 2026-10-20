"""Latency and throughput measurement"""

import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

WARMUP_ITERATIONS = 50
LATENCY_ITERATIONS = 300
THROUGHPUT_ITERATIONS = 50

Clock = Callable[[], int]
"""Returns the current time in nanoseconds"""


@dataclass(frozen=True)
class Timings:
    """Wall-clock durations of the timed calls of one measurement, in milliseconds"""

    raw_ms: tuple[float, ...]

    @property
    def p50_ms(self) -> float:
        return float(np.percentile(self.raw_ms, 50))

    @property
    def p95_ms(self) -> float:
        return float(np.percentile(self.raw_ms, 95))

    def throughput(self, batch_size: int) -> float:
        """Images per second over all timed calls, each of which processed ``batch_size`` images"""
        return batch_size * len(self.raw_ms) / (sum(self.raw_ms) / 1_000)


def time_calls(
    call: Callable[[], object],
    *,
    warmup: int,
    iterations: int,
    clock: Clock = time.perf_counter_ns,
) -> Timings:
    """Call ``call`` ``warmup`` times untimed, then ``iterations`` times timed
    ``call`` must return only once its result is available on the host: the protocol measures
    what a caller actually waits for, so a call that merely queues GPU work would under-report.
    Percentiles are exact, computed from every timed call rather than estimated
    """
    if iterations < 1:
        msg = f"iterations must be at least 1, got {iterations}"
        raise ValueError(msg)
    for _ in range(warmup):
        call()
    raw_ms: list[float] = []
    for _ in range(iterations):
        start = clock()
        call()
        raw_ms.append((clock() - start) / 1e6)
    return Timings(tuple(raw_ms))
