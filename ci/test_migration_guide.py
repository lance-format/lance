"""Exercise the migration check against the merge commit a PR workflow checks out."""

import subprocess
from pathlib import Path

import pytest
import yaml

GUIDE = "## Unreleased\nUse the new writer.\n"


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        pytest.param(GUIDE + "Rename the key.\n", 0, id="added"),
        pytest.param(GUIDE.replace("writer", "reader"), 0, id="edited"),
        pytest.param(GUIDE, 1, id="base-branch-only"),
        pytest.param(GUIDE + "  \n", 1, id="blank"),
        pytest.param("## Unreleased\n", 1, id="removed-entry"),
        pytest.param(None, 1, id="deleted-file"),
    ],
)
def test_migration_guide(tmp_path, content, expected):
    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q", "-b", "main")
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.com")
    guide = tmp_path / "docs/src/guide/migration.md"
    guide.parent.mkdir(parents=True)
    guide.write_text(GUIDE)
    git("add", ".")
    git("commit", "-qm", "base")
    git("switch", "-c", "feature")
    if content is None:
        guide.unlink()
    else:
        guide.write_text(content)
    (tmp_path / "change").touch()
    git("add", "-A")
    git("commit", "-qm", "feature")
    git("switch", "main")
    if content == GUIDE:
        # An entry on the base branch must not satisfy an unrelated PR.
        guide.write_text("## Unreleased\nAn unrelated migration.\n")
        git("commit", "-qam", "another PR")
    git("merge", "--no-ff", "--no-edit", "feature")

    path = Path(__file__).resolve().parents[1] / ".github/workflows/migration-guide.yml"
    steps = yaml.safe_load(path.read_text())["jobs"]["check"]["steps"]
    check = next(step["run"] for step in steps if "run" in step)
    result = subprocess.run(
        ["bash", "-e", "-c", check], cwd=tmp_path, capture_output=True, text=True
    )
    assert result.returncode == expected, result.stderr
    if expected:
        assert "docs/src/guide/migration.md" in result.stdout
        assert "no-migration-needed" in result.stdout
