import os
import platform
import subprocess
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread
from urllib.parse import urlsplit

import pytest
import yaml


@pytest.mark.parametrize("workflow", ["rust", "daily-code-coverage", "java"])
def test_rust_workflows_use_shared_mold_installer(workflow):
    path = Path(__file__).resolve().parents[1] / ".github/workflows" / f"{workflow}.yml"
    jobs = yaml.safe_load(path.read_text())["jobs"]
    steps = [step for job in jobs.values() for step in job.get("steps", [])]
    assert any(step.get("run") == "bash ci/install_mold.sh" for step in steps)
    assert not any(
        step.get("uses", "").startswith("rui314/setup-mold@") for step in steps
    )
    if workflow == "rust":
        assert any(
            step.get("run") == "bash ci/install_mold.sh"
            for step in jobs["build-no-lock"]["steps"]
        )


@pytest.mark.parametrize(
    ("initial", "retry"), [(200, None), (618, 200), (618, 618), (404, None)]
)
def test_mold_download(tmp_path, initial, retry):
    release_path = (
        "/rui314/mold/releases/download/v2.40.4/"
        f"mold-2.40.4-{platform.machine()}-linux.tar.gz"
    )
    requests = []

    class ReleaseHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            request = urlsplit(self.path)
            requests.append(request)
            if request.path == release_path:
                self.send_response(302)
                self.send_header("Location", "/fresh" if request.query else "/cached")
                self.end_headers()
                return
            status = {"/cached": initial, "/fresh": retry}.get(request.path) or 404
            self.send_response(status)
            self.end_headers()
            self.wfile.write(b"release archive" if status == 200 else b"download error")

    # Exercise curl's actual redirect and HTTP error handling. Capture the archive
    # passed to tar without changing the host linker.
    script = """
    curl() {
      local url=${!#}
      command curl --noproxy '*' "${@:1:$#-1}" "$MIRROR${url#https://github.com}"
    }
    sudo() {
      case "$1" in
        tar) cp "${!#}" installed ;;
        ln) return 0 ;;
        *) return 1 ;;
      esac
    }
    source "$1"
    """
    installer = Path(__file__).with_name("install_mold.sh").resolve()
    downloads = tmp_path / "temporary downloads"
    downloads.mkdir()
    # Two jobs hitting the same expired redirect must each get a fresh URL.
    runs = 2 if retry == 200 else 1
    with HTTPServer(("127.0.0.1", 0), ReleaseHandler) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            for _ in range(runs):
                result = subprocess.run(
                    ["bash", "-c", script, "bash", str(installer)],
                    cwd=tmp_path,
                    env={
                        **os.environ,
                        "MIRROR": f"http://127.0.0.1:{server.server_port}",
                        "TMPDIR": str(downloads),
                    },
                )
                if initial == 200 or retry == 200:
                    result.check_returncode()
                else:
                    assert result.returncode != 0
        finally:
            server.shutdown()
            thread.join()

    paths = [request.path for request in requests]
    assert list(downloads.iterdir()) == []
    expected = [release_path, "/cached"]
    if retry is not None:
        expected += [release_path, "/fresh"]
        assert len({request.query for request in requests if request.query}) == runs
    assert paths == expected * runs
    installed = tmp_path / "installed"
    if initial == 200 or retry == 200:
        assert installed.read_bytes() == b"release archive"
    else:
        assert not installed.exists()
