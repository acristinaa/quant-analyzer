from qia.analysis.plots import _accuracy_vs_latency
from qia.analysis.summary import Summary


def _summary(config: str, latency_ms: float) -> Summary:
    return Summary(
        model="resnet18",
        config=config,
        target="cpu",
        repeats=1,
        accuracy=0.925,
        latency_p50_ms=latency_ms,
        latency_p50_min_ms=latency_ms,
        latency_p50_max_ms=latency_ms,
        latency_p95_ms=latency_ms,
        throughput_ips=1000.0,
        throughput_min_ips=1000.0,
        throughput_max_ips=1000.0,
        size_mb=10.0,
    )


def test_the_legend_names_only_what_the_chart_shows() -> None:
    # the demo's case: int8 as accurate as fp32 and faster, so the frontier is a single point
    summaries = [_summary("fp32", 4.7), _summary("static_per_channel", 2.3)]

    legend = _accuracy_vs_latency(summaries).legends[0]

    assert [text.get_text() for text in legend.get_texts()] == ["FP32", "static, min-max"]
