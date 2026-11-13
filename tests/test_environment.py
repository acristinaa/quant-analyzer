"""Tests for recording the code version, machine and libraries of a run (FR8)"""

import os
import re

import onnxruntime as ort
import pytest

from qia import environment


def test_commit_comes_from_package_metadata_when_installed_from_github(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metadata = {"url": "https://github.com/x/y", "vcs_info": {"vcs": "git", "commit_id": "abc123"}}
    monkeypatch.setattr(environment, "_direct_url", lambda: metadata)

    assert environment.git_commit() == "abc123"


def test_commit_comes_from_git_in_a_local_checkout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(environment, "_direct_url", lambda: {"dir_info": {"editable": True}})

    assert re.fullmatch(r"[0-9a-f]{40}(-dirty)?", environment.git_commit())


def test_run_info_describes_this_machine() -> None:
    info = environment.collect_run_info(seed=0)

    assert info.cpu_model
    assert 1 <= info.physical_cores <= (os.cpu_count() or 1)
    assert info.onnxruntime_version == ort.__version__
