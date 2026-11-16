import csv
import statistics
from collections import defaultdict
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from qia.runtime import Target
from qia.storage.store import Measurement


@dataclass(frozen=True)
class Summary:
    """medians across the valid repeats of one model, configuration and target, with their range"""

    model: str
    config: str
    target: Target
    repeats: int
    accuracy: float
    latency_p50_ms: float
    latency_p50_min_ms: float
    latency_p50_max_ms: float
    latency_p95_ms: float
    throughput_ips: float
    throughput_min_ips: float
    throughput_max_ips: float
    size_mb: float


def summarize(measurements: list[Measurement]) -> list[Summary]:
    """one summary per model, configuration and target, from valid measurements only"""
    groups: dict[tuple[str, str, Target], list[Measurement]] = defaultdict(list)
    for m in measurements:
        if m.invalid_reason is None:
            groups[(m.model, m.config, m.target)].append(m)
    return [_summary(key, group) for key, group in sorted(groups.items())]


def pareto_front(summaries: list[Summary]) -> list[Summary]:
    """configurations no other one beats on both latency and accuracy, fastest first"""
    front = [s for s in summaries if not any(_dominates(other, s) for other in summaries)]
    return sorted(front, key=lambda s: s.latency_p50_ms)


def write_csv(summaries: list[Summary], path: Path) -> None:
    """the committed view of the results database"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=[f.name for f in fields(Summary)])
        writer.writeheader()
        for summary in summaries:
            row = asdict(summary)
            writer.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})


def _summary(key: tuple[str, str, Target], group: list[Measurement]) -> Summary:
    model, config, target = key
    p50 = [m.latency.p50_ms for m in group]
    throughput = [m.throughput.throughput(m.throughput_batch) for m in group]
    return Summary(
        model=model,
        config=config,
        target=target,
        repeats=len(group),
        accuracy=statistics.median(m.accuracy for m in group),
        latency_p50_ms=statistics.median(p50),
        latency_p50_min_ms=min(p50),
        latency_p50_max_ms=max(p50),
        latency_p95_ms=statistics.median(m.latency.p95_ms for m in group),
        throughput_ips=statistics.median(throughput),
        throughput_min_ips=min(throughput),
        throughput_max_ips=max(throughput),
        size_mb=statistics.median(m.size_bytes for m in group) / 1e6,
    )


def _dominates(a: Summary, b: Summary) -> bool:
    at_least_as_good = a.latency_p50_ms <= b.latency_p50_ms and a.accuracy >= b.accuracy
    strictly_better = a.latency_p50_ms < b.latency_p50_ms or a.accuracy > b.accuracy
    return at_least_as_good and strictly_better
