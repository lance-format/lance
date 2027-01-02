"""Check release version selection without contacting GitHub or publishing."""

import os
import runpy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.mark.parametrize(
    ("args", "status"),
    [
        (("14.1.0", "15.0.0-rc.1"), 0),
        (("14.1.0", "14.2.0"), 1),
        (("--detect-only",), 1),
        (("--print-result",), 0),
    ],
)
def test_breaking_change(monkeypatch, capsys, args, status):
    github = Mock()
    repo = github.Github.return_value.get_repo.return_value
    commit = Mock()
    commit.get_pulls.return_value = [
        SimpleNamespace(labels=[SimpleNamespace(name="breaking-change")], html_url="PR")
    ]
    repo.compare.return_value.commits = [commit]
    monkeypatch.setitem(sys.modules, "github", github)
    monkeypatch.setenv("GITHUB_TOKEN", "unused")
    monkeypatch.setenv("GITHUB_REPOSITORY", "test/repo")
    script = Path(__file__).with_name("check_breaking_changes.py")
    monkeypatch.setattr(sys, "argv", [str(script), "base", "head", *args])
    try:
        runpy.run_path(str(script), run_name="__main__")
    except SystemExit as exc:
        assert exc.code == status
    else:
        assert status == 0
    if "--print-result" in args:
        assert capsys.readouterr().out == "true\n"


@pytest.mark.parametrize("script", ["publish_beta.sh", "create_release_branch.sh"])
def test_comparison_failure_stops_before_version_bump(tmp_path, script):
    def git(*args):
        subprocess.run(["git", "-C", tmp_path, *args], check=True, capture_output=True)

    git("init", "-q", "-b", "main")
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.com")
    (tmp_path / "Cargo.toml").write_text('version = "2.1.0-beta.1"\n')
    git("add", "Cargo.toml")
    git("commit", "-qm", "initial")
    git("tag", "-a", "release-root/2.1.0-beta.N", "-m", "Base: 2.0.0-rc.1")
    git("remote", "add", "origin", ".")

    (tmp_path / "github.py").write_text(
        "def Github(token):\n    raise RuntimeError('lookup failed')\n"
    )
    bump = tmp_path / "bump-my-version"
    bump.write_text("#!/bin/sh\ntouch bumped\nexit 42\n")
    bump.chmod(0o755)
    result = subprocess.run(
        ["bash", Path(__file__).with_name(script).resolve()],
        cwd=tmp_path,
        check=False,
        env={
            **os.environ,
            "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
            "PYTHONPATH": str(tmp_path),
            "GITHUB_TOKEN": "unused",
            "GITHUB_REPOSITORY": "test/repo",
        },
        capture_output=True,
        text=True,
    )
    assert "lookup failed" in result.stderr
    assert result.returncode != 0
    assert not (tmp_path / "bumped").exists()
