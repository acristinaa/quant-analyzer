"""Where and with what a benchmark run is produced: code version, machine and libraries (FR8)"""

import contextlib
import json
import platform
import subprocess
from importlib import metadata
from pathlib import Path
from typing import Any

import onnxruntime as ort
import psutil
import torch

from qia.storage.store import RunInfo

_DISTRIBUTION = "quant-analyzer"


def collect_run_info(seed: int) -> RunInfo:
    """Describe the code, machine and libraries this process is running with."""
    return RunInfo(
        git_commit=git_commit(),
        seed=seed,
        cpu_model=cpu_model(),
        physical_cores=psutil.cpu_count(logical=False) or 1,
        gpu_model=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        torch_version=torch.__version__,
        onnxruntime_version=ort.__version__,
        tensorrt_version=_version_of("tensorrt-cu12", "tensorrt"),
    )


def git_commit() -> str:
    commit = _direct_url().get("vcs_info", {}).get("commit_id")
    if isinstance(commit, str):
        return commit
    source = Path(__file__).resolve().parent
    try:
        head = _run(["git", "rev-parse", "HEAD"], cwd=source)
        changes = _run(["git", "status", "--porcelain"], cwd=source)
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{head}-dirty" if changes else head


def cpu_model() -> str:
    """The CPU's marketing name, e.g. "Intel(R) Xeon(R) CPU @ 2.20GHz"."""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    if platform.system() == "Darwin":
        with contextlib.suppress(OSError, subprocess.CalledProcessError):
            return _run(["sysctl", "-n", "machdep.cpu.brand_string"])
    return platform.processor() or "unknown"


def _direct_url() -> dict[str, Any]:
    """How pip installed this package (PEP 610); for a GitHub install, this includes the commit"""
    try:
        text = metadata.distribution(_DISTRIBUTION).read_text("direct_url.json")
    except metadata.PackageNotFoundError:
        return {}
    if not text:
        return {}
    parsed: dict[str, Any] = json.loads(text)
    return parsed


def _version_of(*distributions: str) -> str | None:
    """The installed version of the first of ``distributions`` that is installed, if any."""
    for name in distributions:
        with contextlib.suppress(metadata.PackageNotFoundError):
            return metadata.version(name)
    return None


def _run(command: list[str], cwd: Path | None = None) -> str:
    result = subprocess.run(command, cwd=cwd, capture_output=True, text=True, check=True)
    return result.stdout.strip()
