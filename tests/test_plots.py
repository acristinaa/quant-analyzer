from pathlib import Path

from qia.analysis.plots import write_figures
from qia.analysis.summary import Summary
from qia.runtime import Target

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
TARGETS: tuple[Target, ...] = ("cpu", "gpu")


def _summary(model: str, config: str, target: Target, latency: float) -> Summary:
    return Summary(
        model=model,
        config=config,
        target=target,
        repeats=3,
        accuracy=0.93,
        latency_p50_ms=latency,
        latency_p50_min_ms=latency * 0.95,
        latency_p50_max_ms=latency * 1.05,
        latency_p95_ms=latency * 1.1,
        throughput_ips=1_000 / latency,
        throughput_min_ips=950 / latency,
        throughput_max_ips=1_050 / latency,
        size_mb=44.7 if config == "fp32" else 11.3,
    )


def test_fr9_all_three_charts_are_built_from_summaries_alone(tmp_path: Path) -> None:
    summaries = [
        _summary(model, config, target, latency)
        for model in ("resnet18", "mobilenet_v2")
        for target in TARGETS
        for config, latency in (("fp32", 3.0), ("static_per_tensor", 1.0), ("dynamic", 7.0))
    ]

    paths = write_figures(summaries, tmp_path)

    assert [p.name for p in paths] == ["accuracy_vs_latency.png", "speedup.png", "size.png"]
    assert all(p.read_bytes().startswith(PNG_SIGNATURE) for p in paths)


def test_charts_work_for_an_external_model_measured_on_the_cpu_only(tmp_path: Path) -> None:
    summaries = [
        _summary("their_model", "fp32", "cpu", 2.0),
        _summary("their_model", "static_per_channel", "cpu", 0.8),
    ]

    paths = write_figures(summaries, tmp_path)

    assert all(p.read_bytes().startswith(PNG_SIGNATURE) for p in paths)
