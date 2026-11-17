import pytest

from qia.quantize import onnx as quantization


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers", "production_entropy_bins: run entropy calibration with the real histogram size"
    )


@pytest.fixture(autouse=True)
def coarse_entropy_histogram(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    # the entropy search time grows with the histogram size, not the model, so tests use a coarse
    # histogram unless they are marked production_entropy_bins
    if request.node.get_closest_marker("production_entropy_bins") is None:
        monkeypatch.setattr(quantization, "ENTROPY_HISTOGRAM_BINS", 256)
        monkeypatch.setattr(quantization, "ENTROPY_QUANTIZED_BINS", 16)
