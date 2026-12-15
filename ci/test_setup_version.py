"""Exercise the version argument accepted by the wheel build helper."""

import subprocess
import sys
import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory

SCRIPT = Path(__file__).with_name("setup_version.py").resolve()


def test_wheel_version_keeps_the_major_digit_without_a_prefix():
    with TemporaryDirectory() as work:
        manifest = Path(work) / "python" / "Cargo.toml"
        manifest.parent.mkdir()
        for version in ("16.0.0-beta.18", "16.0.0-rc.1", "16.0.0"):
            for prefix in ("", "v", "V"):
                manifest.write_text('[package]\nversion = "16.0.0"\n')
                subprocess.run(
                    [sys.executable, str(SCRIPT), prefix + version],
                    cwd=work,
                    check=True,
                )
                package = tomllib.loads(manifest.read_text())["package"]
                assert package["version"] == version
