"""Exercise the coverage CLI without building a Rust crate."""

import runpy
import sys
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import patch


def run_coverage(result, *args):
    script = Path(__file__).with_name("coverage.py")
    output, errors = StringIO(), StringIO()
    with (
        patch.object(sys, "argv", [str(script), *args]),
        patch("subprocess.run", return_value=result),
        redirect_stdout(output),
        redirect_stderr(errors),
    ):
        try:
            runpy.run_path(str(script), run_name="__main__")
        except SystemExit as exc:
            return exc.code, output.getvalue(), errors.getvalue()
    return 0, output.getvalue(), errors.getvalue()


def test_failed_coverage_command_propagates_status():
    failure = CompletedProcess([], 101, b"partial coverage", b"test failed\n")
    status, output, errors = run_coverage(failure, "-p", "lance", "-f", "lib.rs")
    assert status == 101
    assert not output
    assert "test failed" in errors


def test_success_still_filters_by_file():
    report = b"/src/lib.rs:\n1| selected\n/src/other.rs:\n1| other\n"
    success = CompletedProcess([], 0, report, b"")
    status, output, errors = run_coverage(success, "-f", "lib.rs")
    assert status == 0
    assert "selected" in output
    assert "other" not in output
    assert not errors
