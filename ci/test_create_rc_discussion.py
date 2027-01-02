"""Check the release vote instructions without posting a discussion."""

import os
import subprocess
from pathlib import Path


def test_python_rc_install_command(tmp_path):
    gh = tmp_path / "gh"
    gh.write_text(
        """#!/bin/bash
for arg in "$@"; do
    if [[ $arg == body=* ]]; then
        printf '%s' "${arg#body=}" > discussion.md
        echo https://example.org/discussions/1
        exit 0
    fi
done
echo '{"data":{"repository":{"id":"repo","discussionCategory":{"id":"vote"}}}}'
"""
    )
    gh.chmod(0o755)
    script = Path(__file__).with_name("create_rc_discussion.sh").resolve()
    result = subprocess.run(
        ["bash", script, "v15.0.0-rc.1", "15.0.0-rc.1"],
        cwd=tmp_path,
        env={
            "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
            "GITHUB_REPOSITORY": "test/repo",
        },
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout == "https://example.org/discussions/1\n"
    assert (
        "pip install --pre --extra-index-url https://pypi.fury.io/lance-format "
        "pylance==15.0.0-rc.1"
    ) in (tmp_path / "discussion.md").read_text().splitlines()
