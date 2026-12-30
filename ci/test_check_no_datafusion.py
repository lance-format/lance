"""Unit tests for the check that keeps `datafusion` out of lance-index.

Run with: pytest ci/test_check_no_datafusion.py
"""

import subprocess

import check_no_datafusion
import pytest

ALLOWED = (
    "datafusion v55.3.0\nlance-datafusion v17.0.0 (/lance)\nlance v17.0.0 (/lance)\n"
)
BROUGHT_BACK = ALLOWED + "lance-index v17.0.0 (/lance) (*)\n"


def fake_cargo(monkeypatch, workspace, package=""):
    """Replace `cargo tree`; an exit code in place of output means it failed."""

    def cargo_tree(*args):
        output = workspace if "--workspace" in args else package
        if isinstance(output, int):
            raise subprocess.CalledProcessError(output, "cargo tree")
        return output

    monkeypatch.setattr(check_no_datafusion, "cargo_tree", cargo_tree)


@pytest.mark.parametrize(
    ("workspace", "expected"),
    [
        pytest.param(ALLOWED, 0, id="allowed_dependents"),
        pytest.param(BROUGHT_BACK, 1, id="brought_back"),
        pytest.param(101, 2, id="cargo_failed"),
        pytest.param("", 2, id="nothing_to_print"),
    ],
)
def test_exit_code(monkeypatch, workspace, expected):
    fake_cargo(monkeypatch, workspace)
    assert check_no_datafusion.main() == expected


@pytest.mark.parametrize(
    ("package", "expected"),
    [
        pytest.param("datafusion\n└── lance-index\n", "└── lance-index", id="path"),
        pytest.param(101, "with the rest of the workspace", id="workspace_only"),
    ],
)
def test_failure_explains_itself(monkeypatch, capsys, package, expected):
    fake_cargo(monkeypatch, BROUGHT_BACK, package)
    assert check_no_datafusion.main() == 1
    captured = capsys.readouterr()
    assert expected in captured.out
    assert "lance-datafusion-exec" in captured.err
