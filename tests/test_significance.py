import pytest

from qia.analysis.significance import Cell, compare, holm, mcnemar_p
from qia.quantize.configs import CONFIGS


def test_mcnemar_p_matches_binomial_tails_computed_by_hand() -> None:
    assert mcnemar_p(0, 0) == 1.0
    assert mcnemar_p(5, 5) == 1.0
    assert mcnemar_p(0, 6) == pytest.approx(2 / 64)
    assert mcnemar_p(20, 8) == pytest.approx(0.0357, abs=1e-4)
    assert mcnemar_p(8, 20) == mcnemar_p(20, 8)


def test_holm_raises_small_p_values_most_and_never_reorders_them() -> None:
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.5, 0.9]) == [1.0, 1.0]


def test_each_configuration_meets_the_baseline_and_those_one_setting_away() -> None:
    configs = list(CONFIGS.values())
    correct: dict[Cell, list[bool]] = {("m", "fp32", "cpu"): [True] * 10}
    for config in configs:
        correct[("m", config.name, "cpu")] = [True] * 10

    pairs = {(c.first, c.second) for c in compare(correct, configs, "fp32")}

    assert len(pairs) == 9
    assert ("static_per_tensor", "static_per_channel") in pairs
    assert ("static_per_tensor", "static_per_channel_entropy") not in pairs


def test_disagreements_are_counted_per_side_and_missing_cells_are_left_out() -> None:
    configs = [CONFIGS["dynamic"], CONFIGS["static_per_channel"]]
    correct: dict[Cell, list[bool]] = {
        ("m", "fp32", "gpu"): [True, True, True, False],
        ("m", "static_per_channel", "gpu"): [True, False, False, True],
    }

    (comparison,) = compare(correct, configs, "fp32")

    assert (comparison.only_first, comparison.only_second) == (2, 1)
    assert (comparison.accuracy_first, comparison.accuracy_second) == (0.75, 0.5)
    assert comparison.p_value == 1.0
