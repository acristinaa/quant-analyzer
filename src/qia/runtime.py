"""ONNX Runtime sessions for each benchmark target, and where their nodes actually run"""

import json
import tempfile
from collections import Counter
from pathlib import Path
from typing import Literal

import numpy as np
import numpy.typing as npt
import onnx
import onnxruntime as ort

Target = Literal["cpu", "gpu"]

PROVIDER: dict[Target, str] = {
    "cpu": "CPUExecutionProvider",
    "gpu": "TensorrtExecutionProvider",
}
OPT_BATCH = 64
"""Batch size the TensorRT engine is tuned for: the throughput batch in docs/PROTOCOL.md"""
MAX_BATCH = 100
"""Largest batch the TensorRT engine accepts: the accuracy batch in docs/PROTOCOL.md"""

Placement = Counter[tuple[str, str]]
"""How many nodes ran, per (execution provider, operator type)"""


def create_session(
    model_path: Path,
    target: Target,
    *,
    threads: int | None = None,
    engine_cache: Path | None = None,
    profile_dir: Path | None = None,
) -> ort.InferenceSession:
    """An inference session configured for ``target`` as docs/PROTOCOL.md specifies.
    CPU sessions keep ONNX Runtime's graph optimizations, which fuse quantize, convolve and
    dequantize steps into integer kernels. GPU sessions disable them, because TensorRT optimizes
    the graph itself and ONNX Runtime's rewrites moved nodes out of TensorRT onto the CPU.
    """
    options = ort.SessionOptions()
    if threads is not None:
        options.intra_op_num_threads = threads
    if profile_dir is not None:
        options.enable_profiling = True
        options.profile_file_prefix = str(profile_dir / "profile")
    if target == "cpu":
        return ort.InferenceSession(str(model_path), options, providers=[PROVIDER["cpu"]])

    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    name, image = input_spec(model_path)
    trt_options = {
        "trt_profile_min_shapes": f"{name}:1x{image}",
        "trt_profile_opt_shapes": f"{name}:{OPT_BATCH}x{image}",
        "trt_profile_max_shapes": f"{name}:{MAX_BATCH}x{image}",
    }
    if engine_cache is not None:
        trt_options["trt_engine_cache_enable"] = "True"
        trt_options["trt_engine_cache_path"] = str(engine_cache)
    return ort.InferenceSession(
        str(model_path), options, providers=[(PROVIDER["gpu"], trt_options), PROVIDER["cpu"]]
    )


def node_placement(
    model_path: Path,
    target: Target,
    batch: npt.NDArray[np.float32],
    *,
    engine_cache: Path | None = None,
) -> Placement:
    """Run ``batch`` once with the profiler on and count where each node executed."""
    # Validity check 3 in docs/PROTOCOL.md: ONNX Runtime silently moves nodes a provider rejects
    # to the CPU, so the requested provider says nothing about where the work happened.
    with tempfile.TemporaryDirectory() as tmp:
        session = create_session(
            model_path, target, engine_cache=engine_cache, profile_dir=Path(tmp)
        )
        session.run(None, {session.get_inputs()[0].name: batch})
        events = json.loads(Path(session.end_profiling()).read_text())
    return Counter(
        (event["args"]["provider"], event["args"]["op_name"])
        for event in events
        if event.get("cat") == "Node" and event["name"].endswith("_kernel_time")
    )


def runs_entirely_on(placement: Placement, target: Target) -> bool:
    """whether every node in ``placement`` ran on ``target``'s execution provider"""
    return {provider for provider, _ in placement} == {PROVIDER[target]}


def input_spec(model_path: Path) -> tuple[str, str]:
    """The model's input name and per-image shape, e.g. ``("input", "3x32x32")``"""
    graph_input = onnx.load(str(model_path), load_external_data=False).graph.input[0]
    dims = graph_input.type.tensor_type.shape.dim[1:]
    return graph_input.name, "x".join(str(d.dim_value) for d in dims)
