import csv
import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from qia.quantize.configs import QuantConfig
from qia.runtime import Target

Cell = tuple[str, str, Target]  # model, configuration, target


@dataclass(frozen=True)
class Comparison:
    """two configurations of one model on one target, compared image by image"""

    model: str
    target: Target
    first: str
    second: str
    accuracy_first: float
    accuracy_second: float
    only_first: int  # images only the first configuration classifies correctly
    only_second: int
    p_value: float  # exact mcnemar test, two-sided
    p_holm: float  # corrected for the number of comparisons made


def mcnemar_p(only_first: int, only_second: int) -> float:
    """two-sided exact p-value that both are equally accurate, given their disagreements"""
    # with no real difference each disagreement is a coin flip, so the smaller side follows a
    # binomial distribution with probability one half
    disagreements = only_first + only_second
    tail = sum(math.comb(disagreements, k) for k in range(min(only_first, only_second) + 1))
    return min(1.0, 2 * tail / (1 << disagreements))


def holm(p_values: Sequence[float]) -> list[float]:
    """holm-adjusted p-values, in the order given"""
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted = [0.0] * len(p_values)
    largest = 0.0
    for rank, index in enumerate(order):
        largest = max(largest, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = largest
    return adjusted


def compare(
    correct: Mapping[Cell, Sequence[bool]], configs: Sequence[QuantConfig], baseline: str
) -> list[Comparison]:
    """every configuration against the baseline, and static ones that differ in one setting"""
    pairs = [(baseline, config.name) for config in configs]
    static = [config for config in configs if config.static]
    pairs += [
        (a.name, b.name)
        for a, b in itertools.combinations(static, 2)
        if (a.per_channel != b.per_channel) != (a.calibration != b.calibration)
    ]
    groups = sorted({(model, target) for model, _, target in correct})
    tested = [
        (model, target, first, second)
        for model, target in groups
        for first, second in pairs
        if (model, first, target) in correct and (model, second, target) in correct
    ]
    counts = [
        _disagreements(correct[(model, first, target)], correct[(model, second, target)])
        for model, target, first, second in tested
    ]
    p_values = [mcnemar_p(only_first, only_second) for only_first, only_second in counts]
    return [
        Comparison(
            model=model,
            target=target,
            first=first,
            second=second,
            accuracy_first=_accuracy(correct[(model, first, target)]),
            accuracy_second=_accuracy(correct[(model, second, target)]),
            only_first=only_first,
            only_second=only_second,
            p_value=p_value,
            p_holm=p_holm,
        )
        for (model, target, first, second), (only_first, only_second), p_value, p_holm in zip(
            tested, counts, p_values, holm(p_values), strict=True
        )
    ]


def write_comparisons(comparisons: Sequence[Comparison], path: Path) -> None:
    """one row per comparison"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=[f.name for f in fields(Comparison)])
        writer.writeheader()
        for comparison in comparisons:
            row = asdict(comparison)
            writer.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()})


def _disagreements(first: Sequence[bool], second: Sequence[bool]) -> tuple[int, int]:
    """how many images only the first, and only the second, classifies correctly"""
    pairs = list(zip(first, second, strict=True))
    return sum(a and not b for a, b in pairs), sum(b and not a for a, b in pairs)


def _accuracy(results: Sequence[bool]) -> float:
    return sum(results) / len(results)
