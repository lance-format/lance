# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

import subprocess
import sys

import pytest

from . import venv_manager
from .venv_manager import _lance_namespace_dependency, _pip_install


@pytest.mark.parametrize(
    ("version", "expected"),
    [
        ("2.0.1", "lance-namespace<0.7"),
        ("5.0.0", "lance-namespace<0.7"),
        ("6.0.0", "lance-namespace>=0.7.2,<0.8"),
        ("7.2.0", "lance-namespace>=0.8.0,<0.9"),
        ("11.0.0", "lance-namespace>=0.8.0,<0.9"),
        ("12.0.0", "lance-namespace>=0.11.1,<0.12"),
        ("13.0.0", "lance-namespace>=0.11.1,<0.12"),
        ("14.0.0", "lance-namespace>=0.13.0,<0.14"),
    ],
)
def test_lance_namespace_dependency(version: str, expected: str):
    assert _lance_namespace_dependency(version) == expected


def test_persistent_venv_rebuilds_a_marker_without_test_dependencies(
    monkeypatch, tmp_path
):
    version = "15.0.0"
    venv_path = tmp_path / "venv"
    executor = venv_manager.VenvExecutor(version, venv_path, persistent=True)

    def create_venv(*args, **kwargs):
        executor.python_path.parent.mkdir(parents=True)
        executor.python_path.touch()

    create_venv()
    python_version = f"{sys.version_info.major}.{sys.version_info.minor}"
    (venv_path / ".compat_ref").write_text(f"{version}\n{python_version}")

    installs = []
    monkeypatch.delenv("COMPAT_PREBUILT_REF", raising=False)
    monkeypatch.setattr(venv_manager.subprocess, "run", create_venv)
    monkeypatch.setattr(
        venv_manager,
        "_pip_install",
        lambda python, requirements: installs.append(requirements),
    )
    executor.create()
    assert len(installs) == 1
    assert "numpy" in installs[0]

    venv_manager.VenvExecutor(version, venv_path, persistent=True).create()
    assert len(installs) == 1


@pytest.fixture
def no_sleep(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr(venv_manager.time, "sleep", sleeps.append)
    return sleeps


def test_pip_install_failure_includes_pip_output(monkeypatch, no_sleep):
    calls: list[list[str]] = []

    def failing_run(cmd, **kwargs):
        calls.append(cmd)
        raise subprocess.CalledProcessError(
            2, cmd, output="resolving deps", stderr="No matching distribution found"
        )

    monkeypatch.setattr(venv_manager.subprocess, "run", failing_run)
    with pytest.raises(RuntimeError) as exc_info:
        _pip_install("python", ["pylance==0.38.0"])
    # The error must surface pip's captured output, which CalledProcessError hides.
    message = str(exc_info.value)
    assert "No matching distribution found" in message
    assert "resolving deps" in message
    assert "pylance==0.38.0" in message
    assert len(calls) == venv_manager._PIP_INSTALL_ATTEMPTS
    assert len(no_sleep) == venv_manager._PIP_INSTALL_ATTEMPTS - 1


def test_pip_install_retries_transient_failure(monkeypatch, no_sleep):
    calls: list[list[str]] = []

    def flaky_run(cmd, **kwargs):
        calls.append(cmd)
        if len(calls) == 1:
            raise subprocess.CalledProcessError(
                2, cmd, output="", stderr="ReadTimeoutError: pypi.fury.io"
            )

    monkeypatch.setattr(venv_manager.subprocess, "run", flaky_run)
    _pip_install("python", ["pylance==0.38.0"])
    assert len(calls) == 2
    assert len(no_sleep) == 1


def test_pip_install_succeeds_first_try_without_sleeping(monkeypatch, no_sleep):
    calls: list[list[str]] = []
    monkeypatch.setattr(
        venv_manager.subprocess, "run", lambda cmd, **kwargs: calls.append(cmd)
    )
    _pip_install("python", ["pytest"])
    assert calls == [["python", "-m", "pip", "install", "--quiet", "pytest"]]
    assert no_sleep == []
